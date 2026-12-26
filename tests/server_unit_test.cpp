#include "server/http_protocol.hpp"
#include "server/mjpeg_channel.hpp"
#include "server/obs_server.hpp"
#include "server/socket_io.hpp"
#include "server/sse_channel.hpp"
#include "server/svg_file_writer.hpp"
#include "server/web/camera_page.hpp"
#include "overlay/flat_face.hpp"
#include "server/web/emotion_page.hpp"
#include "server/web/mask_page.hpp"
#include "server/web/reactions_page.hpp"
#include "test_macros.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <poll.h>
#include <sstream>
#include <string>
#include <string_view>
#include <sys/eventfd.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

using namespace ofe;

std::string read_file_all(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

std::string recv_until_double_lf(int fd) {
    std::string out;
    char buf[2048];
    for (int i = 0; i < 16 && out.find("\n\n") == std::string::npos; ++i) {
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        out.append(buf, static_cast<size_t>(n));
    }
    return out;
}

bool has_svg_staging_files(const std::string& dir) {
    DIR* dp = ::opendir(dir.c_str());
    CHECK(dp != nullptr);
    bool found = false;
    while (dirent* ent = ::readdir(dp)) {
        const std::string name(ent->d_name);
        if (name.rfind(".obs_smartcam_svg_", 0) == 0) {
            found = true;
            break;
        }
    }
    ::closedir(dp);
    return found;
}

size_t count_open_fds() {
    DIR* dp = ::opendir("/proc/self/fd");
    CHECK(dp != nullptr);
    size_t count = 0;
    while (dirent* ent = ::readdir(dp)) {
        if (std::strcmp(ent->d_name, ".") != 0 && std::strcmp(ent->d_name, "..") != 0) {
            ++count;
        }
    }
    ::closedir(dp);
    return count;
}

size_t count_substring_occurrences(std::string_view haystack, std::string_view needle) {
    if (needle.empty()) return 0;
    size_t count = 0;
    size_t pos = 0;
    while ((pos = haystack.find(needle, pos)) != std::string_view::npos) {
        ++count;
        pos += needle.size();
    }
    return count;
}

// Single-threaded RAII stderr pipe capture for verifying throttled diagnostics deterministically.
class ScopedStderrCapture {
public:
    ScopedStderrCapture() {
        std::fflush(stderr);
        CHECK(::pipe(pipe_fds_) == 0);
        saved_fd_ = ::dup(STDERR_FILENO);
        CHECK(saved_fd_ >= 0);
        CHECK(::dup2(pipe_fds_[1], STDERR_FILENO) == STDERR_FILENO);
    }

    ~ScopedStderrCapture() {
        restore();
        if (pipe_fds_[0] >= 0) ::close(pipe_fds_[0]);
    }

    std::string finish() {
        restore();
        std::string captured;
        char buf[1024];
        while (true) {
            const ssize_t n = ::read(pipe_fds_[0], buf, sizeof(buf));
            if (n > 0) {
                captured.append(buf, static_cast<size_t>(n));
            } else if (n < 0 && errno == EINTR) {
                continue;
            } else {
                break;
            }
        }
        if (pipe_fds_[0] >= 0) {
            ::close(pipe_fds_[0]);
            pipe_fds_[0] = -1;
        }
        return captured;
    }

private:
    void restore() {
        if (saved_fd_ >= 0) {
            std::fflush(stderr);
            ::dup2(saved_fd_, STDERR_FILENO);
            ::close(saved_fd_);
            saved_fd_ = -1;
        }
        if (pipe_fds_[1] >= 0) {
            ::close(pipe_fds_[1]);
            pipe_fds_[1] = -1;
        }
    }

    int pipe_fds_[2] = {-1, -1};
    int saved_fd_ = -1;
};

void test_http_protocol_helpers() {
    // Request-line parsing
    HttpRequestLine rl{};
    CHECK(parse_http_request_line("GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n", rl));
    CHECK(rl.method == "GET" && rl.target == "/health" && rl.query.empty() && rl.version == "HTTP/1.1");

    CHECK(parse_http_request_line("POST /api/reactions/trigger?username=foo&name=hearts HTTP/1.0\n", rl));
    CHECK(rl.method == "POST" && rl.target == "/api/reactions/trigger" &&
          rl.query == "username=foo&name=hearts" && rl.version == "HTTP/1.0");

    CHECK(parse_http_request_line("OPTIONS * HTTP/1.1\r\n", rl));
    CHECK(rl.method == "OPTIONS" && rl.target == "*" && rl.query.empty() && rl.version == "HTTP/1.1");
    CHECK(!parse_http_request_line("GET * HTTP/1.1\r\n", rl));
    CHECK(!parse_http_request_line("POST * HTTP/1.1\r\n", rl));
    CHECK(!parse_http_request_line("HEAD * HTTP/1.1\r\n", rl));
    CHECK(!parse_http_request_line("DELETE * HTTP/1.1\r\n", rl));

    CHECK(parse_http_request_line("GET /mask?shape=blob&motion=1 HTTP/1.1\r\nHost: localhost\r\n\r\n", rl));
    CHECK(rl.method == "GET" && rl.target == "/mask" && rl.query == "shape=blob&motion=1");
    CHECK(parse_http_request_line("HEAD /emoji/Happiness.svg HTTP/1.0\n", rl));
    CHECK(rl.method == "HEAD" && rl.target == "/emoji/Happiness.svg" && rl.version == "HTTP/1.0");
    CHECK(parse_http_request_line("GET /?empty_q= HTTP/1.1", rl));
    CHECK(rl.target == "/" && rl.query == "empty_q=");

    // Reject malformed lines, control chars, bad versions, and cross-line space scanning
    CHECK(!parse_http_request_line("", rl));
    CHECK(!parse_http_request_line("\r\n", rl));
    CHECK(!parse_http_request_line("   ", rl));
    CHECK(!parse_http_request_line(" GET / HTTP/1.1\r\n", rl));
    CHECK(!parse_http_request_line("GET  / HTTP/1.1\r\n", rl));
    CHECK(!parse_http_request_line("GET / HTTP/1.1 extra\r\n", rl));
    CHECK(!parse_http_request_line("ABCDEFGHIJKLMNOPQ / HTTP/1.1\r\n", rl)); // method len > 16
    CHECK(!parse_http_request_line("GET /health\r\nHost: foo bar\r\n", rl));
    CHECK(!parse_http_request_line("get /health HTTP/1.1\r\n", rl));
    CHECK(!parse_http_request_line("GET health HTTP/1.1\r\n", rl));
    CHECK(!parse_http_request_line("GET /health HTTP/2.0\r\n", rl));
    CHECK(!parse_http_request_line("GET /a /b HTTP/1.1\r\n", rl));
    CHECK(!parse_http_request_line("GET /bad\tpath HTTP/1.1\r\n", rl));
    CHECK(!parse_http_request_line("GET /bad\rpath HTTP/1.1\r\n", rl));
    CHECK(!parse_http_request_line("GET /bad\x01path HTTP/1.1\r\n", rl));
    CHECK(!parse_http_request_line("GET /bad\x7fpath HTTP/1.1\r\n", rl));
    const std::string with_nul = std::string("GET /a") + '\0' + "b HTTP/1.1\r\n";
    CHECK(!parse_http_request_line(with_nul, rl));

    // Strict HTTP header block framing validation (RFC 9110 / 9112)
    CHECK(validate_http_header_block("GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n"));
    CHECK(validate_http_header_block("GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"));
    CHECK(validate_http_header_block("GET /health HTTP/1.0\r\n"));
    CHECK(validate_http_header_block("GET /health HTTP/1.0\r\n\r\n"));
    CHECK(validate_http_header_block("GET / HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Tab: a\tb\r\n"));
    CHECK(validate_http_header_block("GET / HTTP/1.1\r\nX-!#$%&'*+-.^_`|~9: ok\r\n"));
    CHECK(!validate_http_header_block(""));
    CHECK(!validate_http_header_block("\r\n"));
    CHECK(!validate_http_header_block("\r\n\r\n"));
    CHECK(!validate_http_header_block("GET /health HTTP/1.1\r\nHost: 127.0.0.1"));
    CHECK(!validate_http_header_block("GET /health HTTP/1.1\nHost: 127.0.0.1\r\n"));
    CHECK(!validate_http_header_block("GET /health HTTP/1.1\r\nHost: 127.0.0.1\nX-A: 1\r\n"));
    CHECK(!validate_http_header_block("GET /health HTTP/1.1\r\nHost: 127.0.0.1\rX-A: 1\r\n"));
    CHECK(!validate_http_header_block("GET /health HTTP/1.1\r\n\r\nHost: 127.0.0.1\r\n"));
    CHECK(!validate_http_header_block("GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n\r\n"));
    CHECK(!validate_http_header_block("GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n obs-fold\r\n"));
    CHECK(!validate_http_header_block("GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\tobs-fold\r\n"));
    CHECK(!validate_http_header_block("GET /health HTTP/1.1\r\nHost : 127.0.0.1\r\n"));
    CHECK(!validate_http_header_block("GET /health HTTP/1.1\r\nHost\t: 127.0.0.1\r\n"));
    CHECK(!validate_http_header_block("GET /health HTTP/1.1\r\n: empty-name\r\n"));
    CHECK(!validate_http_header_block("GET /health HTTP/1.1\r\nNoColonLine\r\n"));
    CHECK(!validate_http_header_block("GET /health HTTP/1.1\r\nBad(Name): 1\r\n"));
    CHECK(!validate_http_header_block("GET /health HTTP/1.1\r\nX-Ctl: a\x01" "b\r\n"));
    CHECK(!validate_http_header_block("GET /health HTTP/1.1\r\nX-Del: a\x7f" "b\r\n"));
    const std::string hdr_with_nul =
        std::string("GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Nul: a") + '\0' + "b\r\n";
    CHECK(!validate_http_header_block(hdr_with_nul));

    // Exact '&'-delimited query parameter matching including R10-06 edge delimiters
    CHECK(find_query_param("username=foo&name=hearts", "name") == std::optional<std::string_view>("hearts"));
    CHECK(find_query_param("name=fireworks&other=1", "name") == std::optional<std::string_view>("fireworks"));
    CHECK(find_query_param("a=1&name=first&name=second", "name") == std::optional<std::string_view>("first"));
    CHECK(find_query_param("flag&name=lasers", "flag") == std::optional<std::string_view>(""));
    CHECK(find_query_param("flag&name=lasers", "name") == std::optional<std::string_view>("lasers"));
    CHECK(find_query_param("a=1&name=&b=2", "name") == std::optional<std::string_view>(""));
    CHECK(find_query_param("&name=hearts", "name") == std::optional<std::string_view>("hearts"));
    CHECK(find_query_param("name=hearts&", "name") == std::optional<std::string_view>("hearts"));
    CHECK(find_query_param("a=1&&name=hearts", "name") == std::optional<std::string_view>("hearts"));
    CHECK(find_query_param("name=a=b", "name") == std::optional<std::string_view>("a=b"));
    CHECK(find_query_param("name=a=b=c&other=1", "name") == std::optional<std::string_view>("a=b=c"));
    CHECK(find_query_param("a=1&flag", "flag") == std::optional<std::string_view>(""));
    CHECK(find_query_param("a=1&flag", "a") == std::optional<std::string_view>("1"));
    CHECK(find_query_param("a=1&flag&b=2", "flag") == std::optional<std::string_view>(""));
    CHECK(find_query_param("a=1&name=hearts&", "name") == std::optional<std::string_view>("hearts"));
    CHECK(!find_query_param("&&&", "name").has_value());
    CHECK(!find_query_param("=val", "val").has_value());
    CHECK(!find_query_param("foo_name=hearts", "name").has_value());
    CHECK(!find_query_param("name_foo=hearts", "name").has_value());
    CHECK(!find_query_param("", "name").has_value());
    CHECK(!find_query_param("name=hearts", "").has_value());

    // Loopback-only origin validation (case-insensitive RFC 3986 scheme & host)
    CHECK(is_loopback_origin("http://127.0.0.1"));
    CHECK(is_loopback_origin("http://127.0.0.1:1"));
    CHECK(is_loopback_origin("http://127.0.0.1:8787"));
    CHECK(is_loopback_origin("HTTP://127.0.0.1:8787"));
    CHECK(is_loopback_origin("http://localhost"));
    CHECK(is_loopback_origin("http://localhost:8080"));
    CHECK(is_loopback_origin("HtTp://LoCaLhOsT:8080"));
    CHECK(is_loopback_origin("HTTP://LOCALHOST"));
    CHECK(is_loopback_origin("http://[::1]"));
    CHECK(is_loopback_origin("http://[::1]:65535"));
    CHECK(is_loopback_origin("HTTP://[::1]:8787"));
    CHECK(!is_loopback_origin("HTTPS://LOCALHOST:8787"));
    CHECK(!is_loopback_origin(""));
    CHECK(!is_loopback_origin("null"));
    CHECK(!is_loopback_origin("https://localhost:8787"));
    CHECK(!is_loopback_origin("http://evil.example"));
    CHECK(!is_loopback_origin("http://127.0.0.1.evil.com"));
    CHECK(!is_loopback_origin("http://localhost.evil.com:8787"));
    CHECK(!is_loopback_origin("http://127.0.0.1:080"));
    CHECK(!is_loopback_origin("http://localhost:0"));
    CHECK(!is_loopback_origin("http://localhost:65536"));
    CHECK(!is_loopback_origin("http://localhost:"));
    CHECK(!is_loopback_origin("http://localhost:8787/"));
    CHECK(!is_loopback_origin("http://localhost:8787/path"));
    CHECK(!is_loopback_origin("http://localhost:8787\r\nX-Evil: 1"));

    // Host / Origin / Sec-Fetch-Site header extraction & validation helpers
    const HostHeader h_none = extract_host_header("GET /health HTTP/1.1\r\nUser-Agent: test\r\n\r\n");
    CHECK(!h_none.present && !h_none.duplicate && h_none.value.empty());

    const HostHeader h_ok = extract_host_header("GET /health HTTP/1.1\r\nhOsT: \t 127.0.0.1:8787 \t\r\n\r\n");
    CHECK(h_ok.present && !h_ok.duplicate && h_ok.value == "127.0.0.1:8787");

    const HostHeader h_dup = extract_host_header(
        "GET /health HTTP/1.1\r\nHost: 127.0.0.1:8787\r\nHost: localhost:8787\r\n\r\n");
    CHECK(h_dup.present && h_dup.duplicate && h_dup.value.empty());

    const HostHeader h_space_before_colon =
        extract_host_header("GET /health HTTP/1.1\r\nHost : 127.0.0.1:8787\r\n\r\n");
    CHECK(!h_space_before_colon.present);

    // is_allowed_host on default loopback bind
    CHECK(is_allowed_host("127.0.0.1:8787", "127.0.0.1", 8787));
    CHECK(is_allowed_host("127.0.0.1", "127.0.0.1", 8787));
    CHECK(is_allowed_host("localhost:8787", "127.0.0.1", 8787));
    CHECK(is_allowed_host("LOCALHOST:8787", "127.0.0.1", 8787));
    CHECK(is_allowed_host("localhost", "127.0.0.1", 8787));
    CHECK(is_allowed_host("[::1]:8787", "127.0.0.1", 8787));
    CHECK(is_allowed_host("[::1]", "127.0.0.1", 8787));
    CHECK(!is_allowed_host("127.0.0.1:9999", "127.0.0.1", 8787));
    CHECK(!is_allowed_host("localhost:9999", "127.0.0.1", 8787));
    CHECK(!is_allowed_host("[::1]:9999", "127.0.0.1", 8787));
    CHECK(!is_allowed_host("evil.example:8787", "127.0.0.1", 8787));
    CHECK(!is_allowed_host("evil.example", "127.0.0.1", 8787));
    CHECK(!is_allowed_host("127.0.0.1.evil.com:8787", "127.0.0.1", 8787));
    CHECK(!is_allowed_host("127.0.0.1:", "127.0.0.1", 8787));
    CHECK(!is_allowed_host("127.0.0.1:0", "127.0.0.1", 8787));
    CHECK(!is_allowed_host("127.0.0.1:08787", "127.0.0.1", 8787));
    CHECK(!is_allowed_host("127.0.0.1:65536", "127.0.0.1", 8787));
    CHECK(!is_allowed_host("", "127.0.0.1", 8787));
    CHECK(!is_allowed_host("127.0.0.1/path", "127.0.0.1", 8787));
    CHECK(!is_allowed_host("user@127.0.0.1", "127.0.0.1", 8787));
    CHECK(!is_allowed_host("::1", "127.0.0.1", 8787));

    // is_allowed_host on custom LAN IP bind
    CHECK(is_allowed_host("192.168.1.50:8787", "192.168.1.50", 8787));
    CHECK(is_allowed_host("192.168.1.50", "192.168.1.50", 8787));
    CHECK(is_allowed_host("localhost:8787", "192.168.1.50", 8787));
    CHECK(!is_allowed_host("192.168.1.50:9999", "192.168.1.50", 8787));
    CHECK(!is_allowed_host("192.168.1.51:8787", "192.168.1.50", 8787));

    // is_allowed_host on wildcard 0.0.0.0 bind
    CHECK(is_allowed_host("192.168.1.50:8787", "0.0.0.0", 8787));
    CHECK(is_allowed_host("192.168.1.50", "0.0.0.0", 8787));
    CHECK(is_allowed_host("obs.lan:9000", "0.0.0.0", 8787));
    CHECK(is_allowed_host("[fe80::1]:8787", "0.0.0.0", 8787));
    for (const char* local : {"obs-pc:8787", "OBS-PC.Local", "cam.home.arpa", "localhost:8787", "10.0.0.2"}) {
        CHECK(is_allowed_host(local, "0.0.0.0", 8787));
    }
    // DNS rebinding: a public name pointing at this machine must not reach the webcam.
    for (const char* rebound : {"evil.example:8787", "192.168.1.50.evil.com", "lan.evil.com", "evilhome.arpa"}) {
        CHECK(!is_allowed_host(rebound, "0.0.0.0", 8787));
    }
    CHECK(!is_allowed_host("", "0.0.0.0", 8787));
    CHECK(!is_allowed_host("bad/host", "0.0.0.0", 8787));
    CHECK(!is_allowed_host("user@host", "0.0.0.0", 8787));
    CHECK(!is_allowed_host("host:0", "0.0.0.0", 8787));
    CHECK(!is_allowed_host("host:99999", "0.0.0.0", 8787));
    CHECK(!is_allowed_host("..bad", "0.0.0.0", 8787));
    CHECK(!is_allowed_host("[invalid]", "0.0.0.0", 8787));

    // extract_origin_header & extract_sec_fetch_site
    const OriginHeader o_none = extract_origin_header("GET / HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    CHECK(!o_none.present && !o_none.ambiguous && o_none.value.empty());

    const OriginHeader o_one = extract_origin_header(
        "GET / HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin:  http://localhost:8787 \r\n\r\n");
    CHECK(o_one.present && !o_one.ambiguous && o_one.value == "http://localhost:8787");

    const OriginHeader o_dup = extract_origin_header(
        "GET / HTTP/1.1\r\nOrigin: http://localhost:8787\r\nOrigin: http://localhost:8787\r\n\r\n");
    CHECK(o_dup.present && o_dup.ambiguous && o_dup.value.empty());

    CHECK(extract_sec_fetch_site("GET / HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n").empty());
    CHECK(extract_sec_fetch_site("GET / HTTP/1.1\r\nSec-Fetch-Site: Cross-Site\r\n\r\n") == "Cross-Site");
    CHECK(extract_sec_fetch_site(
              "GET / HTTP/1.1\r\nSec-Fetch-Site: same-origin\r\nSec-Fetch-Site: cross-site\r\n\r\n") ==
          "cross-site");
    CHECK(extract_sec_fetch_site(
              "GET / HTTP/1.1\r\nSec-Fetch-Site: same-origin\r\nSec-Fetch-Site: same-site\r\n\r\n") ==
          "cross-site");
    CHECK(!extract_sec_fetch_site("GET / HTTP/1.1\r\nSec-Fetch-Site: \r\n\r\n").empty());

    // is_allowed_origin_for_request (fail-closed W3C Fetch Metadata allowlist)
    ServerConfig local_cfg{};
    local_cfg.host = "127.0.0.1";
    local_cfg.port = 8787;
    CHECK(is_allowed_origin_for_request(o_none, "", "127.0.0.1:8787", local_cfg));
    CHECK(is_allowed_origin_for_request(o_none, "same-origin", "127.0.0.1:8787", local_cfg));
    CHECK(is_allowed_origin_for_request(o_none, "Same-Origin", "127.0.0.1:8787", local_cfg));
    CHECK(is_allowed_origin_for_request(o_none, "same-site", "127.0.0.1:8787", local_cfg));
    CHECK(is_allowed_origin_for_request(o_none, "SAME-SITE", "127.0.0.1:8787", local_cfg));
    CHECK(is_allowed_origin_for_request(o_none, "none", "127.0.0.1:8787", local_cfg));
    CHECK(is_allowed_origin_for_request(o_none, "NONE", "127.0.0.1:8787", local_cfg));
    CHECK(!is_allowed_origin_for_request(o_none, "cross-site", "127.0.0.1:8787", local_cfg));
    CHECK(!is_allowed_origin_for_request(o_none, "CROSS-SITE", "127.0.0.1:8787", local_cfg));
    CHECK(!is_allowed_origin_for_request(o_none, "same-origin, cross-site", "127.0.0.1:8787", local_cfg));
    CHECK(!is_allowed_origin_for_request(o_none, "same-origin, same-site", "127.0.0.1:8787", local_cfg));
    CHECK(!is_allowed_origin_for_request(o_none, "unknown-token", "127.0.0.1:8787", local_cfg));
    CHECK(is_allowed_origin_for_request(o_one, "same-origin", "127.0.0.1:8787", local_cfg));
    CHECK(!is_allowed_origin_for_request(o_one, "Cross-Site", "127.0.0.1:8787", local_cfg));
    CHECK(!is_allowed_origin_for_request(o_dup, "", "127.0.0.1:8787", local_cfg));
    CHECK(!is_allowed_origin_for_request(OriginHeader{true, false, "null"}, "", "127.0.0.1:8787", local_cfg));
    CHECK(!is_allowed_origin_for_request(OriginHeader{true, false, "http://evil.example"}, "",
                                         "127.0.0.1:8787", local_cfg));

    ServerConfig lan_cfg{};
    lan_cfg.host = "192.168.1.50";
    lan_cfg.port = 8787;
    CHECK(is_allowed_origin_for_request(OriginHeader{true, false, "http://192.168.1.50:8787"}, "",
                                        "192.168.1.50:8787", lan_cfg));
    CHECK(is_allowed_origin_for_request(OriginHeader{true, false, "HTTP://192.168.1.50:8787"}, "",
                                        "192.168.1.50:8787", lan_cfg));
    CHECK(is_allowed_origin_for_request(OriginHeader{true, false, "http://192.168.1.50"}, "",
                                        "192.168.1.50", lan_cfg));
    CHECK(!is_allowed_origin_for_request(OriginHeader{true, false, "http://192.168.1.50:9999"}, "",
                                         "192.168.1.50:8787", lan_cfg));
    // No port means port 80: another web server on this machine, not this one.
    CHECK(!is_allowed_origin_for_request(OriginHeader{true, false, "http://192.168.1.50"}, "",
                                         "192.168.1.50:8787", lan_cfg));
    CHECK(!is_allowed_origin_for_request(OriginHeader{true, false, "https://192.168.1.50:8787"}, "",
                                         "192.168.1.50:8787", lan_cfg));
    CHECK(!is_allowed_origin_for_request(OriginHeader{true, false, "HTTPS://192.168.1.50:8787"}, "",
                                         "192.168.1.50:8787", lan_cfg));

    ServerConfig any_cfg{};
    any_cfg.host = "0.0.0.0";
    any_cfg.port = 8787;
    CHECK(is_allowed_origin_for_request(OriginHeader{true, false, "http://192.168.1.50:8787"}, "",
                                        "192.168.1.50:8787", any_cfg));
    CHECK(is_allowed_origin_for_request(OriginHeader{true, false, "HtTp://192.168.1.50:8787"}, "",
                                        "192.168.1.50:8787", any_cfg));
    CHECK(is_allowed_origin_for_request(OriginHeader{true, false, "http://192.168.1.50:8787"}, "",
                                        "192.168.1.50:8787", "0.0.0.0", 8787));
    CHECK(!is_allowed_origin_for_request(OriginHeader{true, false, "http://evil.example:8787"}, "",
                                         "192.168.1.50:8787", any_cfg));
    CHECK(!is_allowed_origin_for_request(OriginHeader{true, false, "http://evil.example"}, "", "", any_cfg));

    // Centralized CORS/CORP header helpers in http_protocol.hpp
    CHECK(kNoSniffHeader == "X-Content-Type-Options: nosniff\r\n");
    CHECK(kCorpSameSite == "Cross-Origin-Resource-Policy: same-site\r\n");
    CHECK(kVaryOriginHeader == "Vary: Origin\r\n");

    std::string hdr = "Vary: Origin\r\n";
    append_loopback_cors_header(hdr, "http://127.0.0.1:8787");
    CHECK(hdr == "Vary: Origin\r\nAccess-Control-Allow-Origin: http://127.0.0.1:8787\r\n");

    hdr.clear();
    append_loopback_cors_header(hdr, "http://localhost:8787");
    CHECK(hdr == "Access-Control-Allow-Origin: http://localhost:8787\r\n");

    hdr.clear();
    append_loopback_cors_header(hdr, "HTTP://LOCALHOST:8787");
    CHECK(hdr == "Access-Control-Allow-Origin: HTTP://LOCALHOST:8787\r\n");

    hdr.clear();
    append_loopback_cors_header(hdr, "http://[::1]:9000");
    CHECK(hdr == "Access-Control-Allow-Origin: http://[::1]:9000\r\n");

    hdr.clear();
    append_loopback_cors_header(hdr, "http://evil.example");
    append_loopback_cors_header(hdr, "https://localhost:8787");
    append_loopback_cors_header(hdr, "http://localhost:8787\r\nX-Inject: 1");
    append_loopback_cors_header(hdr, "http://192.168.1.10:8787");
    append_loopback_cors_header(hdr, "");
    CHECK(hdr.empty());

    // R10-02: is_allowed_host() and is_allowed_origin_for_request() fail closed on invalid bind_port
    {
        const OriginHeader absent{false, false, {}};
        const OriginHeader loopback{true, false, "http://127.0.0.1:8787"};
        const OriginHeader loopback_noport{true, false, "http://localhost"};
        const OriginHeader lan_noport{true, false, "http://192.168.1.50"};
        const OriginHeader lan_port{true, false, "http://192.168.1.50:8787"};

        for (int bad_port : {-8787, -1, 0, 65536, 100000}) {
            // is_allowed_host() rejects invalid bind_port across loopback, LAN, and 0.0.0.0
            CHECK(!is_allowed_host("127.0.0.1:8787", "127.0.0.1", bad_port));
            CHECK(!is_allowed_host("127.0.0.1", "127.0.0.1", bad_port));
            CHECK(!is_allowed_host("localhost:8787", "127.0.0.1", bad_port));
            CHECK(!is_allowed_host("localhost", "127.0.0.1", bad_port));
            CHECK(!is_allowed_host("[::1]", "127.0.0.1", bad_port));
            CHECK(!is_allowed_host("192.168.1.50:8787", "192.168.1.50", bad_port));
            CHECK(!is_allowed_host("192.168.1.50", "192.168.1.50", bad_port));
            CHECK(!is_allowed_host("192.168.1.50:8787", "0.0.0.0", bad_port));
            CHECK(!is_allowed_host("192.168.1.50", "0.0.0.0", bad_port));
            CHECK(!is_allowed_host("obs.lan:9000", "0.0.0.0", bad_port));
            CHECK(!is_allowed_host("[fe80::1]:8787", "0.0.0.0", bad_port));

            // is_allowed_origin_for_request() rejects invalid bind_port across loopback, LAN, absent-origin, and 0.0.0.0
            CHECK(!is_allowed_origin_for_request(absent, "", "127.0.0.1:8787", "127.0.0.1", bad_port));
            CHECK(!is_allowed_origin_for_request(absent, "same-origin", "127.0.0.1:8787", "127.0.0.1", bad_port));
            CHECK(!is_allowed_origin_for_request(absent, "same-site", "192.168.1.50:8787", "192.168.1.50", bad_port));
            CHECK(!is_allowed_origin_for_request(absent, "none", "192.168.1.50:8787", "0.0.0.0", bad_port));
            CHECK(!is_allowed_origin_for_request(loopback, "", "127.0.0.1:8787", "127.0.0.1", bad_port));
            CHECK(!is_allowed_origin_for_request(loopback_noport, "", "localhost", "127.0.0.1", bad_port));
            CHECK(!is_allowed_origin_for_request(lan_noport, "", "192.168.1.50", "192.168.1.50", bad_port));
            CHECK(!is_allowed_origin_for_request(lan_port, "", "192.168.1.50:8787", "192.168.1.50", bad_port));
            CHECK(!is_allowed_origin_for_request(lan_port, "", "192.168.1.50:8787", "0.0.0.0", bad_port));
            CHECK(!is_allowed_origin_for_request(loopback, "", "127.0.0.1:8787", "0.0.0.0", bad_port));
            CHECK(!is_allowed_origin_for_request(absent, "", "192.168.1.50:8787", "0.0.0.0", bad_port));
        }

        // Boundary valid ports 1 and 65535 remain accepted
        CHECK(is_allowed_host("127.0.0.1:1", "127.0.0.1", 1));
        CHECK(is_allowed_host("127.0.0.1:65535", "127.0.0.1", 65535));
        CHECK(is_allowed_host("192.168.1.50:1", "192.168.1.50", 1));
        CHECK(is_allowed_host("192.168.1.50:65535", "0.0.0.0", 65535));
        CHECK(is_allowed_origin_for_request(absent, "", "127.0.0.1:1", "127.0.0.1", 1));
        CHECK(is_allowed_origin_for_request(loopback, "", "127.0.0.1:65535", "127.0.0.1", 65535));
        CHECK(is_allowed_origin_for_request(OriginHeader{true, false, "http://192.168.1.50:65535"}, "",
                                            "192.168.1.50:65535", "192.168.1.50", 65535));
        CHECK(is_allowed_origin_for_request(OriginHeader{true, false, "http://192.168.1.50:1"}, "",
                                            "192.168.1.50:1", "0.0.0.0", 1));
    }
}

void test_embedded_web_overlay_and_svg_contracts() {
    // Reactions page embedded HTML contract
    const std::string_view react_html = kReactionsPageHtml;
    CHECK(react_html.find("OBS Gesture Reactions") != std::string_view::npos);
    CHECK(react_html.find("/api/reactions/events") != std::string_view::npos);
    CHECK(react_html.find("tid < lastTriggerId") != std::string_view::npos);
    CHECK(react_html.find("typeof st.trigger_id !== \"number\" || !Number.isFinite(st.trigger_id)") !=
          std::string_view::npos);
    CHECK(react_html.find("effects.length = 0;") != std::string_view::npos);
    CHECK(react_html.find("es !== src") != std::string_view::npos);
    CHECK(react_html.find("if (debugMode) {\n    const PREVIEW") != std::string_view::npos);
    CHECK(react_html.find("if (e.ctrlKey || e.metaKey || e.altKey) return;") != std::string_view::npos);
    CHECK(react_html.find("Number.isFinite(st.progress) ? clamp(st.progress, 0, 1) : 0") != std::string_view::npos);
    CHECK(react_html.find("window.addEventListener(\"online\"") != std::string_view::npos);
    CHECK(react_html.find("} else {\n      retryDelayMs = 500;\n      resize();\n      connect();\n      startLoop();") !=
          std::string_view::npos);
    CHECK(react_html.find("function draw(now) {\n    rafId = null;") != std::string_view::npos);
    CHECK(react_html.find("if (!ev || !ev.persisted) destroyed = true;") != std::string_view::npos);
    CHECK(react_html.find("window.addEventListener(\"pageshow\"") != std::string_view::npos);
    CHECK(react_html.find("beforeunload") == std::string_view::npos);
    CHECK(react_html.find("Number.isFinite(anchor.x) && Number.isFinite(anchor.y)") != std::string_view::npos);
    CHECK(react_html.find("framedMode && st.framed_anchor ? st.framed_anchor : st.anchor") != std::string_view::npos);
    CHECK(react_html.find("retryDelayMs = 500;\n      resize();\n      connect();") != std::string_view::npos);

    // Mask page embedded HTML contract (including R06-01/R06-02 regression)
    const std::string_view mask_html = kMaskPageHtml;
    CHECK(mask_html.find("/api/framing/events") != std::string_view::npos);
    CHECK(mask_html.find("baseRadiusFor(") != std::string_view::npos);
    CHECK(mask_html.find("mode === \"mask\" && featherPx > 0") != std::string_view::npos);
    CHECK(mask_html.find("document.documentElement.addEventListener(\"pointerleave\"") != std::string_view::npos);
    CHECK(mask_html.find("document.addEventListener(\"mouseleave\"") != std::string_view::npos);
    CHECK(mask_html.find("let lastHudText = \"\";") != std::string_view::npos);
    CHECK(mask_html.find("if (hudText !== lastHudText)") != std::string_view::npos);
    CHECK(mask_html.find("window.addEventListener(\"blur\"") != std::string_view::npos);
    CHECK(mask_html.find("connectFrameSse") != std::string_view::npos);
    CHECK(mask_html.find("connectEmoSse") != std::string_view::npos);
    CHECK(mask_html.find("getParticleGlowSprite") != std::string_view::npos);
    CHECK(mask_html.find("Number.isFinite") != std::string_view::npos);
    CHECK(mask_html.find("canSpawn") != std::string_view::npos);
    CHECK(mask_html.find("if (e.ctrlKey || e.metaKey || e.altKey) return;") != std::string_view::npos);
    CHECK(mask_html.find("!phys.pointerActive && phys.lastMotionTs > 0 && now - phys.lastMotionTs > 450") !=
          std::string_view::npos);
    CHECK(mask_html.find("now - phys.lastMotionTs > 1000") != std::string_view::npos);
    CHECK(mask_html.find("Number.isFinite(st.face.x) && Number.isFinite(st.face.y)") != std::string_view::npos);
    CHECK(mask_html.find("st.ts ||") == std::string_view::npos);
    CHECK(mask_html.find("phys.rawVx = -phys.rawVx;") != std::string_view::npos);
    CHECK(mask_html.find("shadowColor") == std::string_view::npos);
    CHECK(mask_html.find("fxCtx.shadowBlur = 0;") != std::string_view::npos);
    CHECK(mask_html.find("ctx.shadowBlur = 0;") != std::string_view::npos);
    CHECK(mask_html.find("window.addEventListener(\"online\"") != std::string_view::npos);
    CHECK(mask_html.find("frameDelayMs = 500;\n      emoDelayMs = 500;") != std::string_view::npos);
    CHECK(mask_html.find("function draw(now) {\n    rafId = null;") != std::string_view::npos);
    CHECK(mask_html.find("function resetPhysicsState()") != std::string_view::npos);
    CHECK(mask_html.find("function drawFireTongues(targetCtx, pts, r0, t, act, speed, pal)") !=
          std::string_view::npos);
    CHECK(mask_html.find("function updateAndDrawParticles(targetCtx, pts, r0, dt, t, act, pal, isWhiteMask, canSpawn = true)") !=
          std::string_view::npos);
    CHECK(mask_html.find("if (!ev || !ev.persisted) destroyed = true;") != std::string_view::npos);
    CHECK(mask_html.find("window.addEventListener(\"pageshow\"") != std::string_view::npos);
    CHECK(mask_html.find("beforeunload") == std::string_view::npos);
    CHECK(mask_html.find("parseFloat(") == std::string_view::npos);
    CHECK(mask_html.find("const v = Number(s);") != std::string_view::npos);
    CHECK(mask_html.find("emoDelayMs = 500;\n      resize();\n      connectSse();") != std::string_view::npos);
    CHECK(mask_html.find("const defaultPalette = style === \"fluid\" ? \"blue\" : \"fire\";") !=
          std::string_view::npos);
    CHECK(mask_html.find("(params.get(\"palette\") || \"\").trim().toLowerCase()") != std::string_view::npos);
    CHECK(mask_html.find("if (!PALETTE_KEYS.includes(paletteKey)) paletteKey = defaultPalette;") !=
          std::string_view::npos);
    CHECK(mask_html.find("function clearPointer() {\n    if (!phys.pointerActive) return;") !=
          std::string_view::npos);
    CHECK(mask_html.find("function clearCanvases() {\n    ctx.clearRect(0, 0, w, h);\n    if (fxCanvas.width > 0 && fxCanvas.height > 0) {") !=
          std::string_view::npos);
    CHECK(mask_html.find("particles.length = 0;\n      clearCanvases();\n      clearPointer();") !=
          std::string_view::npos);
    CHECK(mask_html.find("particles.length = 0;\n    clearCanvases();\n    clearPointer();") !=
          std::string_view::npos);
    CHECK(mask_html.find("} else {\n      frameDelayMs = 500;\n      emoDelayMs = 500;\n      resize();\n      connectSse();\n      startLoop();") !=
          std::string_view::npos);
    CHECK(mask_html.find("for (let k = 0; k < count; k++) {\n      const i = Math.floor((k * pts.length) / count);\n      const p = pts[i];") !=
          std::string_view::npos);
    CHECK(mask_html.find("i += step") == std::string_view::npos);
    CHECK(mask_html.find("fbm(theta * 2.0 + 1.4, t * 2.1)") != std::string_view::npos);
    CHECK(mask_html.find("fbm(theta * 1.4") == std::string_view::npos);
    CHECK(mask_html.find("fbm(theta * 1.4, t * 2.1)") == std::string_view::npos);

    // Camera page embedded HTML contract (strict decoupling from /api/emotion/events + R06-01/R06-02 regression)
    const std::string_view cam_html = kCameraPageHtml;
    CHECK(cam_html.find("OBS Auto-Framed Camera") != std::string_view::npos);
    CHECK(cam_html.find("/api/framing/events") != std::string_view::npos);
    CHECK(cam_html.find("/api/emotion/events") == std::string_view::npos);
    CHECK(cam_html.find("getParticleGlowSprite") != std::string_view::npos);
    CHECK(cam_html.find("Number.isFinite") != std::string_view::npos);
    CHECK(cam_html.find("resetMotionInput") != std::string_view::npos);
    CHECK(cam_html.find("es !== src") != std::string_view::npos);
    CHECK(cam_html.find("streamGen") != std::string_view::npos);
    CHECK(cam_html.find("expectedSrc") != std::string_view::npos);
    CHECK(cam_html.find("cam.src = \"\";") != std::string_view::npos);
    CHECK(cam_html.find("sseHadError") != std::string_view::npos);
    CHECK(cam_html.find("if (e.ctrlKey || e.metaKey || e.altKey) return;") != std::string_view::npos);
    CHECK(cam_html.find("needsFramingData()") != std::string_view::npos);
    CHECK(cam_html.find("needsFramingSse") == std::string_view::npos);
    CHECK(cam_html.find("if (!needsFramingData()) return;") != std::string_view::npos);
    CHECK(cam_html.find("onstalled") == std::string_view::npos);
    CHECK(cam_html.find("if (streamTimer !== null) return;") != std::string_view::npos);
    CHECK(cam_html.find("phys.lastMotionTs > 0 && now - phys.lastMotionTs > 450") != std::string_view::npos);
    CHECK(cam_html.find("now - phys.lastMotionTs > 1000") != std::string_view::npos);
    CHECK(cam_html.find("Number.isFinite(st.face.x) && Number.isFinite(st.face.y)") != std::string_view::npos);
    CHECK(cam_html.find("st.ts ||") == std::string_view::npos);
    CHECK(cam_html.find("phys.rawVx = -phys.rawVx;") != std::string_view::npos);
    CHECK(cam_html.find("shadowColor") == std::string_view::npos);
    CHECK(cam_html.find("frontCtx.shadowBlur = 0;") != std::string_view::npos);
    CHECK(cam_html.find("function drawDynamicMask(now) {\n    fxRaf = null;") != std::string_view::npos);
    CHECK(cam_html.find("let cameraEnabled = true;") != std::string_view::npos);
    CHECK(cam_html.find("let sawCameraStatus = false;") != std::string_view::npos);
    CHECK(cam_html.find("miniCtx.clearRect(0, 0, minimap.width, minimap.height);") != std::string_view::npos);
    CHECK(cam_html.find("function resetPhysicsState()") != std::string_view::npos);
    CHECK(cam_html.find("const canvasPts = showBorder ? new Array(steps) : null;") != std::string_view::npos);
    CHECK(cam_html.find("if (!ev || !ev.persisted) destroyed = true;") != std::string_view::npos);
    CHECK(cam_html.find("window.addEventListener(\"pageshow\"") != std::string_view::npos);
    CHECK(cam_html.find("beforeunload") == std::string_view::npos);
    CHECK(cam_html.find("parseFloat(") == std::string_view::npos);
    CHECK(cam_html.find("const v = Number(s);") != std::string_view::npos);
    CHECK(cam_html.find("clamp(parseNum(radiusParam, 24), 0, 4096)") != std::string_view::npos);
    CHECK(cam_html.find("clamp(parseNum(radiusParam, 0), 0, 4096)") != std::string_view::npos);
    CHECK(cam_html.find("clamp(parseNum(blobRadiusParam, defaultRadius), 0.20, 0.49)") != std::string_view::npos);
    CHECK(cam_html.find("startStream(true);\n      sseHadError = false;") != std::string_view::npos);
    CHECK(cam_html.find("sseDelayMs = 500;\n      resizeFx();\n      startStream();") != std::string_view::npos);
    CHECK(cam_html.find("const defaultPalette = shape === \"fluid\" ? \"blue\" : \"fire\";") !=
          std::string_view::npos);
    CHECK(cam_html.find("(params.get(\"palette\") || \"\").trim().toLowerCase()") != std::string_view::npos);
    CHECK(cam_html.find("if (!PALETTE_KEYS.includes(paletteKey)) paletteKey = defaultPalette;") !=
          std::string_view::npos);
    CHECK(cam_html.find("typeof st.zoom === \"number\" && Number.isFinite(st.zoom)") != std::string_view::npos);
    CHECK(cam_html.find("st.motion && typeof st.motion.energy === \"number\" && Number.isFinite(st.motion.energy)") !=
          std::string_view::npos);
    CHECK(cam_html.find("Number.isFinite(st.face.w)") != std::string_view::npos);
    CHECK(cam_html.find("Number.isFinite(st.face.h)") != std::string_view::npos);
    CHECK(cam_html.find("Number.isFinite(st.crop.x)") != std::string_view::npos);
    CHECK(cam_html.find("Number.isFinite(st.crop.h)") != std::string_view::npos);
    CHECK(cam_html.find("function clearFxCanvases() {\n    if (cw > 0 && ch > 0) {\n      backCtx.clearRect(0, 0, cw, ch);\n      frontCtx.clearRect(0, 0, cw, ch);") !=
          std::string_view::npos);
    CHECK(cam_html.find("particles.length = 0;\n      clearFxCanvases();\n      resetPhysicsState();") !=
          std::string_view::npos);
    CHECK(cam_html.find("particles.length = 0;\n    clearFxCanvases();\n    resetPhysicsState();") !=
          std::string_view::npos);
    CHECK(cam_html.find("} else {\n      streamDelayMs = 500;\n      sseDelayMs = 500;\n      resizeFx();\n      startStream();\n      startDynamicMask();") !=
          std::string_view::npos);
    CHECK(cam_html.find("for (let k = 0; k < count; k++) {\n      const i = Math.floor((k * pts.length) / count);\n      const p = pts[i];") !=
          std::string_view::npos);
    CHECK(cam_html.find("i += step") == std::string_view::npos);
    CHECK(cam_html.find("fbm(theta * 2.0 + 1.4, t * 2.1)") != std::string_view::npos);
    CHECK(cam_html.find("fbm(theta * 1.4") == std::string_view::npos);
    CHECK(cam_html.find("fbm(theta * 1.4, t * 2.1)") == std::string_view::npos);

    // Emotion page embedded HTML contract
    const std::string_view emo_html = kEmotionPageHtml;
    CHECK(emo_html.find("OBS Face Emotion Overlay") != std::string_view::npos);
    CHECK(emo_html.find("/api/emotion/events") != std::string_view::npos);
    CHECK(emo_html.find("innerHTML") == std::string_view::npos);
    CHECK(emo_html.find("es !== src") != std::string_view::npos);
    CHECK(emo_html.find("if (e.ctrlKey || e.metaKey || e.altKey) return;") != std::string_view::npos);
    CHECK(emo_html.find("emojiWrap.classList.add(\"unicode\")") != std::string_view::npos);
    CHECK(emo_html.find("emojiWrap.classList.remove(\"unicode\")") != std::string_view::npos);
    CHECK(emo_html.find("cancelPositionRaf()") != std::string_view::npos);
    CHECK(emo_html.find("Number.isFinite(trackBox.x)") != std::string_view::npos);
    CHECK(emo_html.find("Number.isFinite(trackBox.h)") != std::string_view::npos);
    CHECK(emo_html.find("window.addEventListener(\"online\"") != std::string_view::npos);
    CHECK(emo_html.find("} else {\n      retryDelayMs = 500;\n      connect();") != std::string_view::npos);
    CHECK(emo_html.find("/[\\\\]|url\\s*\\(|image-set\\s*\\(/i.test(attrVal)") == std::string_view::npos);
    CHECK(emo_html.find("if (destroyed || document.hidden || !badge.classList.contains(\"visible\")) return;\n          positionRafId = requestAnimationFrame") !=
          std::string_view::npos);
    CHECK(emo_html.find("if (!ev || !ev.persisted) destroyed = true;") != std::string_view::npos);
    CHECK(emo_html.find("window.addEventListener(\"pageshow\"") != std::string_view::npos);
    CHECK(emo_html.find("beforeunload") == std::string_view::npos);
    CHECK(emo_html.find("typeof st.emotion === \"string\" && st.emotion ? st.emotion : \"Neutral\"") !=
          std::string_view::npos);
    CHECK(emo_html.find("typeof st.valence === \"number\" && Number.isFinite(st.valence)") != std::string_view::npos);
    CHECK(emo_html.find("typeof st.arousal === \"number\" && Number.isFinite(st.arousal)") != std::string_view::npos);

    // Embedded SVG assets contract
    const std::string_view empty_svg = emotion_svg("");
    CHECK(empty_svg == R"(<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"></svg>)");
    CHECK(emotion_svg("UnknownMood") == empty_svg);
    for (const char* emo_name : kEmotionNames) {
        const std::string_view svg = emotion_svg(emo_name);
        CHECK(svg.find("<svg") != std::string_view::npos);
        CHECK(svg.find("</svg>") != std::string_view::npos);
        CHECK(svg.find("<script") == std::string_view::npos);
        CHECK(svg != empty_svg);
    }
    CHECK(emotion_svg("Happiness") != emotion_svg("Anger"));

    // Both pages load their art from the server and draw it on a canvas.
    for (const std::string_view html : {react_html, emo_html}) {
        CHECK(html.find("fetch(\"/emoji/art.json\"") != std::string_view::npos);
        CHECK(html.find("innerHTML") == std::string_view::npos);
    }
}

void test_svg_file_writer_and_path_validation() {
    // (a) Direct SvgFileWriter symlink safety, FIFO EINVAL, dedup, single-failure retry, and 2-failure backoff
    {
        char dir_tmpl[] = "/tmp/obs_smartcam_svg_unit_XXXXXX";
        char* dir_cstr = ::mkdtemp(dir_tmpl);
        CHECK(dir_cstr != nullptr);
        const std::string base_dir(dir_cstr);
        std::error_code ec;

        EmotionState happy{};
        happy.enabled = true;
        happy.visible = true;
        happy.emotion = "Happiness";

        EmotionState surprise{};
        surprise.enabled = true;
        surprise.visible = true;
        surprise.emotion = "Surprise";

        EmotionState hidden{};
        hidden.enabled = true;
        hidden.visible = false;

        // Empty path is a safe no-op
        SvgFileWriter writer;
        writer.reset("");
        writer.write(happy);

        // FIFO target fails with EINVAL without unlinking or replacing the FIFO and without staging temp files
        const std::string fifo_path = base_dir + "/target.fifo";
        CHECK(::mkfifo(fifo_path.c_str(), 0600) == 0);
        writer.reset(fifo_path);
        writer.write(happy);
        writer.write(surprise);
        struct stat st{};
        CHECK(::lstat(fifo_path.c_str(), &st) == 0 && S_ISFIFO(st.st_mode));
        CHECK(!has_svg_staging_files(base_dir));

        // Symlink safety + 0644 permissions + dedup + reset() rewrite
        const std::string victim = base_dir + "/victim.txt";
        const std::string out_svg = base_dir + "/out.svg";
        {
            std::ofstream ofs(victim, std::ios::binary | std::ios::trunc);
            ofs << "KEEP_INTACT";
        }
        CHECK(::symlink(victim.c_str(), out_svg.c_str()) == 0);
        CHECK(::symlink(victim.c_str(), (out_svg + ".tmp").c_str()) == 0);

        writer.reset(out_svg);
        writer.write(happy);
        CHECK(read_file_all(victim) == "KEEP_INTACT");
        CHECK(::lstat(out_svg.c_str(), &st) == 0 && S_ISREG(st.st_mode));
        CHECK((st.st_mode & 0777) == 0644);
        const std::string happy_body = read_file_all(out_svg);
        CHECK(happy_body.find("<svg") != std::string::npos);

        // Dedup: deleting out_svg and writing the same Happiness key does not rewrite until key changes or reset()
        CHECK(::unlink(out_svg.c_str()) == 0);
        writer.write(happy);
        CHECK(!std::filesystem::exists(out_svg));
        writer.write(hidden);
        CHECK(std::filesystem::exists(out_svg));
        CHECK(read_file_all(out_svg) != happy_body);

        // Single failure (fail_streak_ == 1) allows immediate retry without waiting 1s
        const std::string retry1_dir = base_dir + "/retry1";
        const std::string retry1_svg = retry1_dir + "/e.svg";
        writer.reset(retry1_svg);
        writer.write(happy); // failure #1
        CHECK(!std::filesystem::exists(retry1_svg));
        CHECK(std::filesystem::create_directory(retry1_dir, ec));
        writer.write(happy); // immediate retry succeeds
        CHECK(std::filesystem::exists(retry1_svg));
        CHECK(read_file_all(retry1_svg).find("<svg") != std::string::npos);

        // 2-failure backoff: 2 consecutive failures on same key suppress writes for 1s, then recover (injected clock)
        const std::string bo_dir = base_dir + "/backoff";
        const std::string bo_svg = bo_dir + "/e.svg";
        const auto bo_t0 = std::chrono::steady_clock::time_point(std::chrono::seconds(500));
        writer.reset(bo_svg);
        writer.write(happy, bo_t0);                                   // failure #1 (fail_streak_ = 1)
        writer.write(happy, bo_t0 + std::chrono::milliseconds(10));   // failure #2 (fail_streak_ = 2, activates 1s backoff)
        CHECK(std::filesystem::create_directory(bo_dir, ec));
        writer.write(happy, bo_t0 + std::chrono::milliseconds(500));  // suppressed during <1s backoff window
        CHECK(!std::filesystem::exists(bo_svg));
        writer.write(happy, bo_t0 + std::chrono::milliseconds(1010)); // backoff elapsed -> recovers and writes cleanly
        CHECK(::lstat(bo_svg.c_str(), &st) == 0 && S_ISREG(st.st_mode) && (st.st_mode & 0777) == 0644);
        CHECK(read_file_all(bo_svg).find("<svg") != std::string::npos);

        std::filesystem::remove_all(base_dir, ec);
    }

    // (b) SvgFileWriter::write() injectable steady_clock seam for deterministic retry-backoff
    {
        char dir_tmpl[] = "/tmp/obs_smartcam_svg_clock_XXXXXX";
        char* dir_cstr = ::mkdtemp(dir_tmpl);
        CHECK(dir_cstr != nullptr);
        const std::string base_dir(dir_cstr);
        const std::string sub_dir = base_dir + "/deferred";
        const std::string out_svg = sub_dir + "/emotion.svg";

        SvgFileWriter writer;
        writer.reset(out_svg);

        EmotionState happy{};
        happy.enabled = true;
        happy.visible = true;
        happy.emotion = "Happiness";

        const auto t0 = std::chrono::steady_clock::time_point(std::chrono::seconds(100));
        writer.write(happy, t0);
        CHECK(!std::filesystem::exists(out_svg));
        writer.write(happy, t0 + std::chrono::milliseconds(100));
        CHECK(!std::filesystem::exists(out_svg));

        std::error_code ec;
        CHECK(std::filesystem::create_directories(sub_dir, ec));
        writer.write(happy, t0 + std::chrono::milliseconds(500));
        CHECK(!std::filesystem::exists(out_svg));

        writer.write(happy, t0 + std::chrono::milliseconds(1100));
        CHECK(std::filesystem::exists(out_svg));
        CHECK(read_file_all(out_svg).find("<svg") != std::string::npos);

        std::filesystem::remove_all(base_dir, ec);
    }

    // (c) Exhaustive deterministic SvgFileWriter tests: exact 1050ms boundary, key-change bypass,
    //     5s warning throttle & reset, FIFO & /dev/null, ENOTDIR & ELOOP, enabled=false, and TSan stress
    {
        char dir_tmpl[] = "/tmp/obs_smartcam_svg_det_XXXXXX";
        char* dir_cstr = ::mkdtemp(dir_tmpl);
        CHECK(dir_cstr != nullptr);
        const std::string base_dir(dir_cstr);
        std::error_code ec;

        EmotionState happy{};
        happy.enabled = true;
        happy.visible = true;
        happy.emotion = "Happiness";

        EmotionState surprise{};
        surprise.enabled = true;
        surprise.visible = true;
        surprise.emotion = "Surprise";

        const auto t0 = std::chrono::steady_clock::time_point(std::chrono::seconds(1000));

        // 2-failure retry backoff suppression + exact 1s post-backoff recovery
        {
            const std::string sub = base_dir + "/recover";
            const std::string out_svg = sub + "/emotion.svg";
            SvgFileWriter writer;
            writer.reset(out_svg);

            writer.write(happy, t0);                                 // fail #1 (streak=1)
            writer.write(happy, t0 + std::chrono::milliseconds(50)); // fail #2 (streak=2, backoff until +1050ms)
            CHECK(!std::filesystem::exists(out_svg));

            CHECK(std::filesystem::create_directories(sub, ec));
            writer.write(happy, t0 + std::chrono::milliseconds(500));  // suppressed
            writer.write(happy, t0 + std::chrono::milliseconds(1049)); // 999ms < 1000ms -> still suppressed
            CHECK(!std::filesystem::exists(out_svg));

            writer.write(happy, t0 + std::chrono::milliseconds(1050)); // exact 1000ms boundary -> recovers!
            CHECK(std::filesystem::exists(out_svg));
            CHECK(read_file_all(out_svg) == emotion_svg("Happiness"));
            struct stat st{};
            CHECK(::lstat(out_svg.c_str(), &st) == 0 && S_ISREG(st.st_mode) && (st.st_mode & 0777) == 0644);
            CHECK(!has_svg_staging_files(sub));
        }

        // Emotion-key change bypasses 2-failure retry backoff immediately
        {
            const std::string sub = base_dir + "/bypass";
            const std::string out_svg = sub + "/emotion.svg";
            SvgFileWriter writer;
            writer.reset(out_svg);

            writer.write(happy, t0);                                  // fail #1
            writer.write(happy, t0 + std::chrono::milliseconds(100)); // fail #2 -> backoff active until +1100ms
            CHECK(std::filesystem::create_directories(sub, ec));

            writer.write(happy, t0 + std::chrono::milliseconds(300)); // same key suppressed
            CHECK(!std::filesystem::exists(out_svg));

            writer.write(surprise, t0 + std::chrono::milliseconds(350)); // different key bypasses backoff!
            CHECK(std::filesystem::exists(out_svg));
            CHECK(read_file_all(out_svg) == emotion_svg("Surprise"));
            CHECK(!has_svg_staging_files(sub));
        }

        // 5s warning-interval throttle and post-recovery warning reset
        {
            const std::string sub = base_dir + "/warn_throttle";
            const std::string out_svg = sub + "/emotion.svg";
            SvgFileWriter writer;
            writer.reset(out_svg);

            std::string captured_err;
            {
                ScopedStderrCapture cap;
                writer.write(happy, t0);                                      // warn #1
                writer.write(happy, t0 + std::chrono::milliseconds(100));     // throttled (< 5s)
                writer.write(surprise, t0 + std::chrono::milliseconds(4999)); // key change bypasses backoff, < 5s -> throttled
                writer.write(happy, t0 + std::chrono::milliseconds(5000));    // exact 5s boundary -> warn #2
                writer.write(surprise, t0 + std::chrono::milliseconds(9999)); // 4999ms since warn #2 -> throttled

                CHECK(std::filesystem::create_directories(sub, ec));
                writer.write(happy, t0 + std::chrono::milliseconds(10050)); // succeeds, resets warn_active_
                CHECK(read_file_all(out_svg) == emotion_svg("Happiness"));

                CHECK(std::filesystem::remove(out_svg, ec));
                CHECK(std::filesystem::create_directory(out_svg, ec));
                writer.write(surprise, t0 + std::chrono::milliseconds(10100)); // warn #3!
                captured_err = cap.finish();
            }
            CHECK(count_substring_occurrences(
                      captured_err, "[obs-smartcam] Warning: failed to write --out-svg") == 3);
            CHECK(!has_svg_staging_files(sub));
        }

        // FIFO and /dev/null rejection without blocking or modifying targets
        {
            const std::string fifo_path = base_dir + "/named_pipe.svg";
            CHECK(::mkfifo(fifo_path.c_str(), 0644) == 0);

            SvgFileWriter writer;
            std::string captured_err;
            {
                ScopedStderrCapture cap;
                writer.reset(fifo_path);
                writer.write(happy, t0);
                writer.reset("/dev/null");
                writer.write(happy, t0 + std::chrono::seconds(10));
                captured_err = cap.finish();
            }
            CHECK(count_substring_occurrences(
                      captured_err, "[obs-smartcam] Warning: failed to write --out-svg") == 2);

            struct stat fifo_st{};
            CHECK(::lstat(fifo_path.c_str(), &fifo_st) == 0 && S_ISFIFO(fifo_st.st_mode));
            struct stat null_st{};
            CHECK(::lstat("/dev/null", &null_st) == 0 && S_ISCHR(null_st.st_mode));
            CHECK(!has_svg_staging_files(base_dir));
        }

        // ENOTDIR and ELOOP rejection leaving zero staging temp files
        {
            const std::string not_a_dir = base_dir + "/plain_file";
            {
                std::ofstream ofs(not_a_dir, std::ios::binary | std::ios::trunc);
                ofs << "NOT_A_DIR";
            }
            const std::string enotdir_target = not_a_dir + "/emotion.svg";

            const std::string loop_a = base_dir + "/loop_a";
            const std::string loop_b = base_dir + "/loop_b";
            CHECK(::symlink(loop_b.c_str(), loop_a.c_str()) == 0);
            CHECK(::symlink(loop_a.c_str(), loop_b.c_str()) == 0);
            const std::string eloop_target = loop_a + "/emotion.svg";

            SvgFileWriter writer;
            writer.reset(enotdir_target);
            writer.write(happy, t0);
            CHECK(read_file_all(not_a_dir) == "NOT_A_DIR");

            writer.reset(eloop_target);
            writer.write(happy, t0 + std::chrono::seconds(10));
            struct stat la_st{};
            struct stat lb_st{};
            CHECK(::lstat(loop_a.c_str(), &la_st) == 0 && S_ISLNK(la_st.st_mode));
            CHECK(::lstat(loop_b.c_str(), &lb_st) == 0 && S_ISLNK(lb_st.st_mode));
            CHECK(!has_svg_staging_files(base_dir));
        }

        // enabled=false && visible=true writes empty SVG output (emotion_svg(""))
        {
            const std::string out_svg = base_dir + "/disabled_visible.svg";
            SvgFileWriter writer;
            writer.reset(out_svg);

            EmotionState dis_vis{};
            dis_vis.enabled = false;
            dis_vis.visible = true;
            dis_vis.emotion = "Happiness";

            writer.write(dis_vis, t0);
            CHECK(std::filesystem::exists(out_svg));
            const std::string empty_svg = read_file_all(out_svg);
            CHECK(empty_svg == emotion_svg(""));
            CHECK(empty_svg != emotion_svg("Happiness"));

            writer.write(happy, t0 + std::chrono::milliseconds(10));
            CHECK(read_file_all(out_svg) == emotion_svg("Happiness"));
            writer.write(dis_vis, t0 + std::chrono::milliseconds(20));
            CHECK(read_file_all(out_svg) == emotion_svg(""));
            CHECK(!has_svg_staging_files(base_dir));
        }

        // Concurrent write() / reset() stress (TSan-safe, zero staging temp files)
        {
            const std::string conc_dir = base_dir + "/concurrent";
            CHECK(std::filesystem::create_directories(conc_dir, ec));
            const std::string path_a = conc_dir + "/a.svg";
            const std::string path_b = conc_dir + "/b.svg";

            SvgFileWriter writer;
            writer.reset(path_a);

            std::vector<std::thread> threads;
            threads.reserve(6);
            for (int w = 0; w < 4; ++w) {
                threads.emplace_back([&, w]() {
                    for (int i = 0; i < 40; ++i) {
                        EmotionState st{};
                        st.enabled = ((i + w) % 5 != 0);
                        st.visible = ((i + w) % 3 != 0);
                        st.emotion = kEmotionNames[static_cast<size_t>((i + w) % kNumEmotions)];
                        writer.write(st, t0 + std::chrono::milliseconds(i * 10 + w));
                    }
                });
            }
            for (int r = 0; r < 2; ++r) {
                threads.emplace_back([&, r]() {
                    for (int i = 0; i < 30; ++i) {
                        if ((i + r) % 3 == 0) {
                            writer.reset(path_a);
                        } else if ((i + r) % 3 == 1) {
                            writer.reset(path_b);
                        } else {
                            writer.reset("");
                        }
                    }
                });
            }
            for (auto& th : threads) {
                th.join();
            }

            writer.reset(path_a);
            writer.write(happy, t0 + std::chrono::seconds(20));
            CHECK(read_file_all(path_a) == emotion_svg("Happiness"));
            CHECK(!has_svg_staging_files(conc_dir));
        }

        std::filesystem::remove_all(base_dir, ec);
    }

    // (d) R10-04: validate_svg_output_path() & SvgFileWriter::write() failing fast with EISDIR
    //     and zero temp files for non-existent trailing-slash paths & directory-reference syntax
    {
        char dir_tmpl[] = "/tmp/obs_smartcam_b04_svg_XXXXXX";
        char* dir_cstr = ::mkdtemp(dir_tmpl);
        CHECK(dir_cstr != nullptr);
        const std::string base_dir(dir_cstr);
        std::error_code ec;

        int err_no = 999;
        std::string err_msg;
        CHECK(validate_svg_output_path("", err_no, &err_msg) && err_no == 0);

        for (const std::string& dir_ref : {std::string("/"), base_dir + "/", base_dir + "/missing/",
                                           base_dir + "/missing_sub/", base_dir + "/missing/nested/",
                                           std::string("."), std::string(".."),
                                           base_dir + "/.", base_dir + "/.."}) {
            err_no = 0;
            err_msg.clear();
            CHECK(!validate_svg_output_path(dir_ref, err_no, &err_msg));
            CHECK(err_no == EISDIR);
            CHECK(!err_msg.empty());
            err_no = 0;
            CHECK(!validate_svg_output_path(dir_ref, err_no) && err_no == EISDIR);
        }

        // Existing directory -> EISDIR
        err_no = 0;
        err_msg.clear();
        CHECK(!validate_svg_output_path(base_dir, err_no, &err_msg));
        CHECK(err_no == EISDIR && !err_msg.empty());

        // Non-regular/non-symlink (/dev/null and FIFO) -> EINVAL
        err_no = 0;
        err_msg.clear();
        CHECK(!validate_svg_output_path("/dev/null", err_no, &err_msg));
        CHECK(err_no == EINVAL && !err_msg.empty());

        const std::string fifo_path = base_dir + "/out.fifo";
        CHECK(::mkfifo(fifo_path.c_str(), 0600) == 0);
        err_no = 0;
        err_msg.clear();
        CHECK(!validate_svg_output_path(fifo_path, err_no, &err_msg));
        CHECK(err_no == EINVAL && !err_msg.empty());

        // Non-ENOENT lstat error (ENOTDIR) preserves errno and message
        err_no = 0;
        err_msg.clear();
        CHECK(!validate_svg_output_path("/dev/null/out.svg", err_no, &err_msg));
        CHECK(err_no == ENOTDIR);
        CHECK(err_msg.find(std::generic_category().message(ENOTDIR)) != std::string::npos);

        // Regular file, non-existent file, and symlink -> valid
        const std::string new_svg = base_dir + "/new.svg";
        err_no = 999;
        CHECK(validate_svg_output_path(new_svg, err_no, &err_msg) && err_no == 0);
        const std::string sym_svg = base_dir + "/dangling.svg";
        CHECK(::symlink((base_dir + "/target.svg").c_str(), sym_svg.c_str()) == 0);
        err_no = 999;
        CHECK(validate_svg_output_path(sym_svg, err_no, &err_msg) && err_no == 0);

        // SvgFileWriter::write() rejects non-existent trailing-slash paths with EISDIR and zero temp files
        SvgFileWriter writer;
        EmotionState happy{};
        happy.enabled = true;
        happy.visible = true;
        happy.emotion = "Happiness";
        const auto t0 = std::chrono::steady_clock::time_point(std::chrono::seconds(2000));
        const std::string missing_trailing = base_dir + "/missing/";

        std::string captured_err;
        {
            ScopedStderrCapture cap;
            writer.reset(missing_trailing);
            writer.write(happy, t0);
            writer.reset(base_dir + "/missing_sub/");
            writer.write(happy, t0 + std::chrono::seconds(10));
            writer.reset(base_dir + "/.");
            writer.write(happy, t0 + std::chrono::seconds(20));
            captured_err = cap.finish();
        }
        CHECK(count_substring_occurrences(
                  captured_err, "[obs-smartcam] Warning: failed to write --out-svg") == 3);
        CHECK(captured_err.find(std::generic_category().message(EISDIR)) != std::string::npos);
        CHECK(!std::filesystem::exists(base_dir + "/missing"));
        CHECK(!std::filesystem::exists(base_dir + "/missing_sub"));
        CHECK(!has_svg_staging_files(base_dir));

        std::filesystem::remove_all(base_dir, ec);
    }
}

void test_socket_io_primitives() {
    // (a) ScopedFd move/reset/self-reset/release RAII semantics
    {
        ScopedFd empty_fd;
        CHECK(!empty_fd.valid() && empty_fd.get() == -1);

        int pfd[2]{-1, -1};
        CHECK(::pipe(pfd) == 0);
        const int rfd = pfd[0];
        const int wfd = pfd[1];
        {
            ScopedFd a(rfd);
            CHECK(a.valid() && a.get() == rfd);
            a.reset(rfd); // self-reset must not close
            CHECK(::fcntl(rfd, F_GETFD) != -1);

            ScopedFd b(std::move(a));
            CHECK(!a.valid() && b.get() == rfd);

            ScopedFd c(wfd);
            c = std::move(b); // closes wfd, takes rfd
            CHECK(::fcntl(wfd, F_GETFD) == -1 && errno == EBADF);
            CHECK(c.get() == rfd && !b.valid());
        }
        CHECK(::fcntl(rfd, F_GETFD) == -1 && errno == EBADF);
    }

    std::atomic<bool> running{true};

    // (b) Negative FD & nullptr guards
    {
        const SendContext ok_ctx{-1, running, std::chrono::steady_clock::now() + std::chrono::seconds(1)};
        CHECK(peer_disconnected(-1));
        CHECK(!send_iov_all_until(-1, nullptr, 0, ok_ctx));
        CHECK(!send_iov_all_until(-1, nullptr, 1, ok_ctx));
        CHECK(!send_all_until(-1, "", ok_ctx));
        CHECK(!send_all_until(-1, "abc", ok_ctx));
        CHECK(!send_all_cancellable(-1, "abc", -1, running));
        graceful_close_http_socket(-1, running);

        int sp[2]{-1, -1};
        CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sp) == 0);
        CHECK(!send_iov_all_until(sp[0], nullptr, 1, ok_ctx));
        CHECK(send_iov_all_until(sp[0], nullptr, 0, ok_ctx));
        CHECK(send_all_until(sp[0], "", ok_ctx));
        ::close(sp[0]);
        ::close(sp[1]);
    }

    // (c) Multi-iovec partial writes + leading/middle/trailing zero-length iovecs + huge deadline
    {
        int pair[2]{-1, -1};
        CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0);
        int small_buf = 4096;
        ::setsockopt(pair[0], SOL_SOCKET, SO_SNDBUF, &small_buf, sizeof(small_buf));
        ::setsockopt(pair[1], SOL_SOCKET, SO_RCVBUF, &small_buf, sizeof(small_buf));

        std::string p1(24 * 1024, 'A');
        std::string p2(24 * 1024, 'B');
        std::string p3(16 * 1024, 'C');
        const std::string expected = p1 + p2 + p3;

        std::string got;
        got.reserve(expected.size());
        std::thread reader([&]() {
            char buf[2048];
            while (got.size() < expected.size()) {
                const ssize_t n = ::recv(pair[1], buf, sizeof(buf), 0);
                if (n <= 0) break;
                got.append(buf, static_cast<size_t>(n));
            }
        });

        iovec iovs[6]{
            {nullptr, 0},
            {p1.data(), p1.size()},
            {nullptr, 0},
            {p2.data(), p2.size()},
            {p3.data(), p3.size()},
            {nullptr, 0},
        };
        const SendContext huge_ctx{
            -1, running, std::chrono::steady_clock::now() + std::chrono::hours(24LL * 365 * 100)};
        CHECK(send_iov_all_until(pair[0], iovs, 6, huge_ctx));
        ::shutdown(pair[0], SHUT_WR);
        reader.join();
        CHECK(got == expected);
        ::close(pair[0]);
        ::close(pair[1]);
    }

    // (d) R10-05: send_iov_all_until() sending > IOV_MAX iovecs (1030 and 2500) cleanly over a socketpair
    for (size_t num_iovs : {size_t{1030}, size_t{2500}}) {
        int pair[2]{-1, -1};
        CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0);
        int small_buf = 4096;
        ::setsockopt(pair[0], SOL_SOCKET, SO_SNDBUF, &small_buf, sizeof(small_buf));
        ::setsockopt(pair[1], SOL_SOCKET, SO_RCVBUF, &small_buf, sizeof(small_buf));

        std::vector<std::string> chunks;
        chunks.reserve(num_iovs);
        std::vector<iovec> iovs(num_iovs);
        std::string expected;
        expected.reserve(num_iovs * 8);

        for (size_t i = 0; i < num_iovs; ++i) {
            if (i == 0 || i == 1023 || i == 1024 || i == 2048 || i == num_iovs - 1) {
                chunks.emplace_back();
                iovs[i] = {nullptr, 0};
            } else {
                std::string chunk(7, static_cast<char>('A' + (i % 26)));
                expected += chunk;
                chunks.push_back(std::move(chunk));
                iovs[i] = {chunks.back().data(), chunks.back().size()};
            }
        }

        std::string got;
        got.reserve(expected.size());
        std::thread reader([&]() {
            char buf[2048];
            while (got.size() < expected.size()) {
                const ssize_t n = ::recv(pair[1], buf, sizeof(buf), 0);
                if (n > 0) {
                    got.append(buf, static_cast<size_t>(n));
                } else if (n < 0 && errno == EINTR) {
                    continue;
                } else {
                    break;
                }
            }
        });

        const SendContext ctx{-1, running, std::chrono::steady_clock::now() + std::chrono::seconds(5)};
        CHECK(send_iov_all_until(pair[0], iovs.data(), iovs.size(), ctx));
        ::shutdown(pair[0], SHUT_WR);
        reader.join();
        CHECK(got == expected);
        ::close(pair[0]);
        ::close(pair[1]);
    }

    // (e) wake_fd cancellation (eventfd POLLIN), wake_fd error (POLLNVAL), vs deadline expiry
    {
        int pair[2]{-1, -1};
        CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0);
        int small_buf = 4096;
        ::setsockopt(pair[0], SOL_SOCKET, SO_SNDBUF, &small_buf, sizeof(small_buf));
        ::setsockopt(pair[1], SOL_SOCKET, SO_RCVBUF, &small_buf, sizeof(small_buf));

        const std::string fill_chunk(4096, 'F');
        while (::send(pair[0], fill_chunk.data(), fill_chunk.size(), MSG_NOSIGNAL | MSG_DONTWAIT) > 0) {
        }

        int efd = ::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
        CHECK(efd >= 0);
        std::thread waker([&]() {
            std::this_thread::sleep_for(std::chrono::milliseconds(40));
            const uint64_t one = 1;
            CHECK(::write(efd, &one, sizeof(one)) == static_cast<ssize_t>(sizeof(one)));
        });
        const auto t0 = std::chrono::steady_clock::now();
        CHECK(!send_all_cancellable(pair[0], "blocked", efd, running, std::chrono::milliseconds(5000)));
        const auto cancel_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                   std::chrono::steady_clock::now() - t0)
                                   .count();
        waker.join();
        CHECK(cancel_ms < 500);

        const int invalid_wake_fd = efd;
        ::close(efd);
        const auto t_nval = std::chrono::steady_clock::now();
        CHECK(!send_all_cancellable(pair[0], "blocked", invalid_wake_fd, running,
                                    std::chrono::milliseconds(5000)));
        const auto nval_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                 std::chrono::steady_clock::now() - t_nval)
                                 .count();
        CHECK(nval_ms < 250);

        int efd2 = ::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
        CHECK(efd2 >= 0);
        const auto t_exp = std::chrono::steady_clock::now();
        CHECK(!send_all_cancellable(pair[0], "blocked", efd2, running, std::chrono::milliseconds(60)));
        const auto exp_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::steady_clock::now() - t_exp)
                                .count();
        CHECK(exp_ms >= 45 && exp_ms < 500);
        ::close(efd2);
        ::close(pair[0]);
        ::close(pair[1]);
    }

    // (f) peer_disconnected(): MSG_PEEK non-destructive unread data vs SHUT_WR
    {
        int pair[2]{-1, -1};
        CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0);
        CHECK(!peer_disconnected(pair[0]));

        const char msg[] = "peek-safe";
        CHECK(::send(pair[1], msg, sizeof(msg) - 1, MSG_NOSIGNAL) ==
              static_cast<ssize_t>(sizeof(msg) - 1));
        CHECK(!peer_disconnected(pair[0]));

        char verify[32]{};
        const ssize_t rn = ::recv(pair[0], verify, sizeof(verify), MSG_DONTWAIT);
        CHECK(rn == static_cast<ssize_t>(sizeof(msg) - 1));
        CHECK(std::string_view(verify, static_cast<size_t>(rn)) == "peek-safe");

        CHECK(::shutdown(pair[1], SHUT_WR) == 0);
        CHECK(peer_disconnected(pair[0]));
        ::close(pair[0]);
        ::close(pair[1]);
    }

    // (g) graceful_close_http_socket(): SHUT_WR EOF + 16 KiB drain cap + running=false no-op
    {
        int pair[2]{-1, -1};
        CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0);
        int big_buf = 64 * 1024;
        ::setsockopt(pair[0], SOL_SOCKET, SO_RCVBUF, &big_buf, sizeof(big_buf));
        ::setsockopt(pair[1], SOL_SOCKET, SO_SNDBUF, &big_buf, sizeof(big_buf));

        std::atomic<bool> stopped{false};
        const std::string payload(24 * 1024, 'D');
        CHECK(::send(pair[1], payload.data(), payload.size(), MSG_NOSIGNAL) ==
              static_cast<ssize_t>(payload.size()));
        graceful_close_http_socket(pair[0], stopped);
        int avail_before = 0;
        ::ioctl(pair[0], FIONREAD, &avail_before);
        CHECK(avail_before == 24 * 1024);

        graceful_close_http_socket(pair[0], running);
        char eof_buf = 0;
        CHECK(::recv(pair[1], &eof_buf, 1, MSG_DONTWAIT) == 0);

        int avail_after = 0;
        ::ioctl(pair[0], FIONREAD, &avail_after);
        CHECK(avail_after == 8 * 1024);
        ::close(pair[0]);
        ::close(pair[1]);
    }

    // (h) Shared wait_fd_until() POLLHUP/POLLIN/POLLOUT, cancellation, and deadline semantics
    {
        const auto far_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);

        CHECK(wait_fd_until(-1, POLLIN, SendContext{-1, running, far_deadline}) ==
              PollWaitStatus::ClosedOrError);

        std::atomic<bool> stopped{false};
        int sp[2]{-1, -1};
        CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sp) == 0);
        CHECK(wait_fd_until(sp[0], POLLIN, SendContext{-1, stopped, far_deadline}) ==
              PollWaitStatus::CancelledOrTimeout);

        const auto past = std::chrono::steady_clock::now() - std::chrono::milliseconds(1);
        CHECK(wait_fd_until(sp[0], POLLIN, SendContext{-1, running, past}) ==
              PollWaitStatus::CancelledOrTimeout);

        const auto short_deadline =
            std::chrono::steady_clock::now() + std::chrono::milliseconds(25);
        PollWaitStatus timeout_status = PollWaitStatus::Retry;
        for (int tries = 0; tries < 5 && timeout_status == PollWaitStatus::Retry; ++tries) {
            timeout_status = wait_fd_until(sp[0], POLLIN, SendContext{-1, running, short_deadline});
        }
        CHECK(timeout_status == PollWaitStatus::CancelledOrTimeout);

        ScopedFd wake(::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC));
        CHECK(wake.valid());
        const uint64_t one = 1;
        CHECK(::write(wake.get(), &one, sizeof(one)) == static_cast<ssize_t>(sizeof(one)));
        CHECK(wait_fd_until(sp[0], POLLIN, SendContext{wake.get(), running, far_deadline}) ==
              PollWaitStatus::CancelledOrTimeout);

        CHECK(wait_fd_until(sp[0], POLLOUT, SendContext{-1, running, far_deadline}) ==
              PollWaitStatus::Ready);
        const char ping = 'x';
        CHECK(::send(sp[1], &ping, 1, MSG_NOSIGNAL) == 1);
        CHECK(wait_fd_until(sp[0], POLLIN, SendContext{-1, running, far_deadline}) ==
              PollWaitStatus::Ready);
        char pong = 0;
        CHECK(::recv(sp[0], &pong, 1, MSG_DONTWAIT) == 1 && pong == 'x');

        const char msg[] = "buffered";
        CHECK(::send(sp[1], msg, sizeof(msg) - 1, MSG_NOSIGNAL) ==
              static_cast<ssize_t>(sizeof(msg) - 1));
        ::close(sp[1]);
        sp[1] = -1;

        CHECK(wait_fd_until(sp[0], POLLOUT, SendContext{-1, running, far_deadline}) ==
              PollWaitStatus::ClosedOrError);
        CHECK(wait_fd_until(sp[0], POLLIN, SendContext{-1, running, far_deadline}) ==
              PollWaitStatus::Ready);

        char drain[32]{};
        const ssize_t n = ::recv(sp[0], drain, sizeof(drain), MSG_DONTWAIT);
        CHECK(n == static_cast<ssize_t>(sizeof(msg) - 1));
        CHECK(std::string_view(drain, static_cast<size_t>(n)) == "buffered");
        CHECK(wait_fd_until(sp[0], POLLIN, SendContext{-1, running, far_deadline}) ==
              PollWaitStatus::Ready);
        CHECK(::recv(sp[0], drain, sizeof(drain), MSG_DONTWAIT) == 0);
        ::close(sp[0]);
    }
}

void test_sse_channel_unit() {
    auto make_constrained_pair = [](int sp[2], int& out_sndbuf) {
        CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sp) == 0);
        int small_buf = 4096;
        ::setsockopt(sp[0], SOL_SOCKET, SO_SNDBUF, &small_buf, sizeof(small_buf));
        ::setsockopt(sp[1], SOL_SOCKET, SO_RCVBUF, &small_buf, sizeof(small_buf));
        socklen_t optlen = sizeof(out_sndbuf);
        out_sndbuf = 4096;
        ::getsockopt(sp[0], SOL_SOCKET, SO_SNDBUF, &out_sndbuf, &optlen);
        timeval tv{1, 0};
        ::setsockopt(sp[1], SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    };

    auto drain_nonblock_str = [](int fd, std::string& out) {
        char buf[4096];
        while (true) {
            const ssize_t n = ::recv(fd, buf, sizeof(buf), MSG_DONTWAIT);
            if (n > 0) {
                out.append(buf, static_cast<size_t>(n));
                continue;
            }
            break;
        }
    };

    auto drain_nonblock_discard = [](int fd) {
        char buf[16384];
        while (::recv(fd, buf, sizeof(buf), MSG_DONTWAIT) > 0) {
        }
    };

    // (a) SseChannel::~SseChannel() closes attached client FDs without explicit close_all()
    {
        int sp[2]{-1, -1};
        CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sp) == 0);
        std::atomic<bool> running{true};
        {
            SseChannel ch;
            ch.reset(R"({"ok":true})");
            CHECK(ch.attach(sp[0], "", -1, running));
            CHECK(ch.client_count() == 1);
            const std::string init = recv_until_double_lf(sp[1]);
            CHECK(init.find("data: {\"ok\":true}") != std::string::npos);
        }
        timeval tv{1, 0};
        ::setsockopt(sp[1], SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        char eof_buf[32];
        CHECK(::recv(sp[1], eof_buf, sizeof(eof_buf), 0) == 0);
        ::close(sp[1]);
    }

    // (b) kMaxSsePendingBytes (>64 KiB) overflow eviction on single oversized partial-write frame
    {
        int sp[2]{-1, -1};
        int sndbuf = 0;
        make_constrained_pair(sp, sndbuf);
        std::atomic<bool> running{true};
        SseChannel ch;
        ch.reset(R"({"step":0})");
        CHECK(ch.attach(sp[0], "", -1, running));
        CHECK(ch.client_count() == 1);
        CHECK(recv_until_double_lf(sp[1]).find("\"step\":0") != std::string::npos);

        const std::string huge_json =
            std::string(R"({"blob":")") + std::string(512 * 1024, 'P') + "\"}";
        ch.publish(huge_json);
        CHECK(ch.client_count() == 0);

        std::string partial;
        char buf[8192];
        ssize_t last_n = -1;
        while ((last_n = ::recv(sp[1], buf, sizeof(buf), 0)) > 0) {
            partial.append(buf, static_cast<size_t>(last_n));
        }
        CHECK(last_n == 0);
        CHECK(!partial.empty() && partial.size() < huge_json.size());
        ::close(sp[1]);
    }

    // (c) Partial-write pending_offset drain + dirty resync
    {
        int sp[2]{-1, -1};
        int sndbuf = 0;
        make_constrained_pair(sp, sndbuf);
        std::atomic<bool> running{true};
        SseChannel ch;
        ch.reset(R"({"init":1})");
        CHECK(ch.attach(sp[0], "", -1, running));
        CHECK(ch.client_count() == 1);
        CHECK(recv_until_double_lf(sp[1]).find("\"init\":1") != std::string::npos);

        const size_t body_len = std::clamp<size_t>(static_cast<size_t>(sndbuf) + 4096, 8192, 48 * 1024);
        size_t total_published = 0;
        int avail = 0;
        for (int i = 0; i < 8; ++i) {
            const std::string msg =
                std::string(R"({"k":)") + std::to_string(i) + R"(,"d":")" + std::string(body_len, 'M') + "\"}";
            total_published += msg.size() + 8;
            ch.publish(msg);
            CHECK(ch.client_count() == 1);
            avail = 0;
            ::ioctl(sp[1], FIONREAD, &avail);
            if (static_cast<size_t>(avail) < total_published) {
                break;
            }
        }
        CHECK(static_cast<size_t>(avail) < total_published);

        ch.publish(R"({"resync":"PARTIAL_RESYNC_OK"})");
        CHECK(ch.client_count() == 1);

        std::string received;
        char small_chunk[512];
        const ssize_t r1 = ::recv(sp[1], small_chunk, sizeof(small_chunk), MSG_DONTWAIT);
        CHECK(r1 > 0);
        received.append(small_chunk, static_cast<size_t>(r1));
        ch.prune_disconnected();
        CHECK(ch.client_count() == 1);

        for (int step = 0; step < 64 && received.find("\"resync\":\"PARTIAL_RESYNC_OK\"") == std::string::npos;
             ++step) {
            drain_nonblock_str(sp[1], received);
            ch.prune_disconnected();
            drain_nonblock_str(sp[1], received);
        }
        CHECK(ch.client_count() == 1);
        CHECK(received.find("\"resync\":\"PARTIAL_RESYNC_OK\"") != std::string::npos);
        ch.close_all();
        ::close(sp[1]);
    }

    // (d) kMaxSseStalls (16) eviction on sustained EAGAIN with small frames
    {
        int sp[2]{-1, -1};
        int sndbuf = 0;
        make_constrained_pair(sp, sndbuf);
        std::atomic<bool> running{true};
        SseChannel ch;
        ch.reset(R"({"s":0})");
        CHECK(ch.attach(sp[0], "", -1, running));
        CHECK(ch.client_count() == 1);
        CHECK(recv_until_double_lf(sp[1]).find("\"s\":0") != std::string::npos);

        const std::string pad(256, 'S');
        int stalls_observed = 0;
        int prev_avail = -1;
        for (int i = 0; i < 1000 && ch.client_count() > 0; ++i) {
            ch.publish(std::string(R"({"n":)") + std::to_string(i) + R"(,"p":")" + pad + "\"}");
            int avail = 0;
            ::ioctl(sp[1], FIONREAD, &avail);
            if (avail == prev_avail) {
                ++stalls_observed;
            } else {
                prev_avail = avail;
            }
        }
        CHECK(ch.client_count() == 0);
        CHECK(stalls_observed >= 1 && stalls_observed <= 20);

        char buf[4096];
        ssize_t n = 0;
        while ((n = ::recv(sp[1], buf, sizeof(buf), 0)) > 0) {
        }
        CHECK(n == 0);
        ::close(sp[1]);
    }

    // (e) Direct socketpair attach() delta delivery while initial snapshot send is paused,
    //     post-close_all() rejection, & reset() recovery
    {
        int sp[2]{-1, -1};
        int sndbuf = 0;
        make_constrained_pair(sp, sndbuf);
        std::atomic<bool> running{true};
        SseChannel ch;
        ch.reset(std::string(R"({"init":")") + std::string(128 * 1024, 'I') + "\"}");

        std::atomic<bool> attach_ok{false};
        std::thread attacher([&]() {
            attach_ok.store(ch.attach(sp[0], "http://localhost:8787", -1, running));
        });

        int avail = 0;
        for (int i = 0; i < 100 && avail == 0; ++i) {
            ::ioctl(sp[1], FIONREAD, &avail);
            if (avail == 0) std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        CHECK(avail > 0);
        CHECK(ch.client_count() == 0);

        ch.publish(R"({"delta":"SOCKETPAIR_DELTA_OK"})");

        const std::string expected_delta = "data: {\"delta\":\"SOCKETPAIR_DELTA_OK\"}\n\n";
        std::string stream;
        char buf[16384];
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(2000);
        while (std::chrono::steady_clock::now() < deadline &&
               stream.find(expected_delta) == std::string::npos) {
            const ssize_t n = ::recv(sp[1], buf, sizeof(buf), MSG_DONTWAIT);
            if (n > 0) {
                stream.append(buf, static_cast<size_t>(n));
            } else {
                // Like the server loop: resends a delta that met a full socket buffer in attach().
                ch.prune_disconnected();
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
        }
        attacher.join();
        CHECK(attach_ok.load());
        CHECK(ch.client_count() == 1);
        CHECK(stream.find("Access-Control-Allow-Origin: http://localhost:8787\r\n") != std::string::npos);
        CHECK(stream.find("IIIIIIIIIIIIIIII") != std::string::npos);
        CHECK(stream.find(expected_delta) != std::string::npos);

        ch.close_all();
        CHECK(ch.client_count() == 0);
        ::close(sp[1]);

        int sp2[2]{-1, -1};
        CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sp2) == 0);
        CHECK(!ch.attach(sp2[0], "", -1, running));
        CHECK(ch.client_count() == 0);
        ::close(sp2[0]);
        ::close(sp2[1]);

        ch.reset(R"({"reopened":true})");
        int sp3[2]{-1, -1};
        CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sp3) == 0);
        CHECK(ch.attach(sp3[0], "", -1, running));
        CHECK(ch.client_count() == 1);
        CHECK(recv_until_double_lf(sp3[1]).find("\"reopened\":true") != std::string::npos);
        ch.close_all();
        ::close(sp3[1]);
    }

    // (f) SseChannel::attach() delta-delivery failure at cap 32 -> zero healthy-slot eviction
    //     and caller retains sole FD ownership
    {
        const size_t fds_before = count_open_fds();
        std::atomic<bool> running{true};
        SseChannel ch;
        ch.reset(R"({"init":0})");

        std::vector<int> healthy_peers;
        healthy_peers.reserve(32);
        for (int i = 0; i < 32; ++i) {
            int sp[2]{-1, -1};
            CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sp) == 0);
            int large_buf = 512 * 1024;
            ::setsockopt(sp[0], SOL_SOCKET, SO_SNDBUF, &large_buf, sizeof(large_buf));
            ::setsockopt(sp[1], SOL_SOCKET, SO_RCVBUF, &large_buf, sizeof(large_buf));
            timeval tv{1, 0};
            ::setsockopt(sp[1], SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
            CHECK(ch.attach(sp[0], "", -1, running));
            CHECK(recv_until_double_lf(sp[1]).find("\"init\":0") != std::string::npos);
            healthy_peers.push_back(sp[1]);
        }
        CHECK(ch.client_count() == 32);

        int sp33[2]{-1, -1};
        CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sp33) == 0);
        int tiny_buf = 4096;
        ::setsockopt(sp33[0], SOL_SOCKET, SO_SNDBUF, &tiny_buf, sizeof(tiny_buf));
        ::setsockopt(sp33[1], SOL_SOCKET, SO_RCVBUF, &tiny_buf, sizeof(tiny_buf));

        ch.publish(std::string(R"({"init":")") + std::string(24 * 1024, 'I') + "\"}");
        CHECK(ch.client_count() == 32);
        for (int pfd : healthy_peers) {
            drain_nonblock_discard(pfd);
        }

        std::atomic<bool> attach_ok{true};
        std::thread attacher([&]() {
            attach_ok.store(ch.attach(sp33[0], "", -1, running));
        });

        int avail = 0;
        for (int i = 0; i < 100 && avail == 0; ++i) {
            ::ioctl(sp33[1], FIONREAD, &avail);
            if (avail == 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
        }
        CHECK(avail > 0);
        CHECK(ch.client_count() == 32);

        ch.publish(std::string(R"({"delta":")") + std::string(200 * 1024, 'D') + "\"}");
        CHECK(ch.client_count() == 32);

        int mid_buf = 32 * 1024;
        ::setsockopt(sp33[0], SOL_SOCKET, SO_SNDBUF, &mid_buf, sizeof(mid_buf));
        char wake_buf[4096];
        CHECK(::recv(sp33[1], wake_buf, sizeof(wake_buf), 0) > 0);

        attacher.join();
        CHECK(!attach_ok.load());
        // Failed attach() must NOT close sp33[0]; caller remains sole owner
        CHECK(::fcntl(sp33[0], F_GETFD) >= 0);
        ::close(sp33[0]);
        ::close(sp33[1]);

        CHECK(ch.client_count() == 32);
        for (int pfd : healthy_peers) {
            drain_nonblock_discard(pfd);
        }
        ch.publish(R"({"verify":"ALL_32_PRESERVED"})");
        for (int pfd : healthy_peers) {
            CHECK(recv_until_double_lf(pfd).find("\"verify\":\"ALL_32_PRESERVED\"") != std::string::npos);
        }
        ch.close_all();
        for (int pfd : healthy_peers) {
            ::close(pfd);
        }
        CHECK(count_open_fds() == fds_before);
    }

    // (g) SseChannel::prune_disconnected() evicting stalled pending-buffer client after kMaxSseStalls
    {
        int sp[2]{-1, -1};
        int sndbuf = 0;
        make_constrained_pair(sp, sndbuf);

        std::atomic<bool> running{true};
        SseChannel ch;
        ch.reset(R"({"p":0})");
        CHECK(ch.attach(sp[0], "", -1, running));
        CHECK(ch.client_count() == 1);
        CHECK(recv_until_double_lf(sp[1]).find("\"p\":0") != std::string::npos);

        const size_t body_len = std::clamp<size_t>(static_cast<size_t>(sndbuf) + 4096, 8192, 48 * 1024);
        size_t total_published = 0;
        int avail = 0;
        for (int i = 0; i < 8; ++i) {
            const std::string msg =
                std::string(R"({"i":)") + std::to_string(i) + R"(,"d":")" + std::string(body_len, 'P') + "\"}";
            total_published += msg.size() + 8;
            ch.publish(msg);
            CHECK(ch.client_count() == 1);
            avail = 0;
            ::ioctl(sp[1], FIONREAD, &avail);
            if (static_cast<size_t>(avail) < total_published) {
                break;
            }
        }
        CHECK(static_cast<size_t>(avail) < total_published);

        for (int tick = 0; tick < 14; ++tick) {
            ch.prune_disconnected();
            CHECK(ch.client_count() == 1);
        }
        ch.prune_disconnected();
        CHECK(ch.client_count() == 0);

        char drain[4096];
        ssize_t n = 0;
        while ((n = ::recv(sp[1], drain, sizeof(drain), 0)) > 0) {
        }
        CHECK(n == 0);
        ::close(sp[1]);
    }

    // (h) SseChannel 32-client capacity eviction ordering (oldest healthy evicted, dead middle slot pruned first)
    //     + RAII ScopedFd single-ownership on failed attach() (zero double-close, zero FD leaks)
    {
        const size_t fds_before = count_open_fds();
        std::atomic<bool> running{true};

        // 1) Capacity eviction at 32-client cap
        {
            SseChannel ch;
            ch.reset(R"({"cap":0})");
            std::vector<int> peers;
            peers.reserve(34);
            for (int i = 0; i < 32; ++i) {
                int sp[2]{-1, -1};
                CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sp) == 0);
                timeval tv{1, 0};
                ::setsockopt(sp[1], SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
                CHECK(ch.attach(sp[0], "", -1, running));
                CHECK(recv_until_double_lf(sp[1]).find("\"cap\":0") != std::string::npos);
                peers.push_back(sp[1]);
            }
            CHECK(ch.client_count() == 32);

            // 33rd healthy client evicts oldest slot (peers[0]) cleanly
            int sp33[2]{-1, -1};
            CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sp33) == 0);
            timeval tv{1, 0};
            ::setsockopt(sp33[1], SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
            CHECK(ch.attach(sp33[0], "", -1, running));
            CHECK(recv_until_double_lf(sp33[1]).find("\"cap\":0") != std::string::npos);
            peers.push_back(sp33[1]);
            CHECK(ch.client_count() == 32);

            char eof_buf[32];
            CHECK(::recv(peers[0], eof_buf, sizeof(eof_buf), 0) == 0);
            ::close(peers[0]);
            peers[0] = -1;

            ch.publish(R"({"cap":1})");
            CHECK(recv_until_double_lf(peers[1]).find("\"cap\":1") != std::string::npos);
            CHECK(recv_until_double_lf(sp33[1]).find("\"cap\":1") != std::string::npos);
            for (size_t i = 2; i < 32; ++i) {
                drain_nonblock_discard(peers[i]);
            }

            // Close dead middle slot (peers[5]) -> 34th attaches by pruning dead slot without evicting peers[1]
            ::close(peers[5]);
            peers[5] = -1;

            int sp34[2]{-1, -1};
            CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sp34) == 0);
            ::setsockopt(sp34[1], SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
            CHECK(ch.attach(sp34[0], "", -1, running));
            CHECK(recv_until_double_lf(sp34[1]).find("\"cap\":1") != std::string::npos);
            peers.push_back(sp34[1]);
            CHECK(ch.client_count() == 32);

            ch.publish(R"({"cap":2})");
            CHECK(recv_until_double_lf(peers[1]).find("\"cap\":2") != std::string::npos);
            CHECK(recv_until_double_lf(sp34[1]).find("\"cap\":2") != std::string::npos);

            ch.close_all();
            CHECK(ch.client_count() == 0);
            for (int pfd : peers) {
                if (pfd >= 0) ::close(pfd);
            }
        }

        // 2) Closed channel: attach() returns false and caller remains sole owner of client_fd
        {
            SseChannel ch;
            ch.reset(R"({"ok":true})");
            ch.close_all();

            int sp[2]{-1, -1};
            CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sp) == 0);
            ScopedFd client_fd(sp[0]);
            ScopedFd peer_fd(sp[1]);

            CHECK(!ch.attach(client_fd.get(), {}, -1, running));
            CHECK(::fcntl(client_fd.get(), F_GETFD) >= 0);
            CHECK(ch.client_count() == 0);
        }

        // 3) Disconnected peer during attach(): returns false and caller remains sole owner
        {
            SseChannel ch;
            ch.reset(R"({"ok":true})");

            int sp[2]{-1, -1};
            CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sp) == 0);
            ScopedFd client_fd(sp[0]);
            ::close(sp[1]);

            CHECK(!ch.attach(client_fd.get(), {}, -1, running));
            CHECK(::fcntl(client_fd.get(), F_GETFD) >= 0);
            CHECK(ch.client_count() == 0);
        }

        // 4) Reset closes all attached ScopedFds cleanly without leak
        {
            SseChannel ch;
            ch.reset(R"({"n":1})");

            int sp[2]{-1, -1};
            CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sp) == 0);
            ScopedFd client_fd(sp[0]);
            ScopedFd peer_fd(sp[1]);

            CHECK(ch.attach(client_fd.get(), {}, -1, running));
            client_fd.release();
            CHECK(ch.client_count() == 1);

            ch.reset(R"({"n":2})");
            CHECK(ch.client_count() == 0);
        }

        CHECK(count_open_fds() == fds_before);
    }
}

void test_mjpeg_channel_unit() {
    const size_t fds_before = count_open_fds();

    // (a) Scatter-gather framing, loopback ACAO vs empty origin, and idle-frame reclamation on disconnect
    {
        MjpegChannel ch;
        ch.reset();
        CHECK(!ch.wants_frame());
        CHECK(ch.client_count() == 0);
        CHECK(ch.attach_stream(-1, "") == MjpegChannel::AttachResult::Failed);

        int sp[2]{-1, -1};
        CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sp) == 0);
        timeval tv{1, 0};
        ::setsockopt(sp[1], SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

        CHECK(ch.attach_stream(sp[0], "http://localhost:8787") == MjpegChannel::AttachResult::Attached);
        CHECK(ch.client_count() == 1);
        CHECK(ch.wants_frame());

        std::string stream_data;
        char buf[2048];
        while (stream_data.find("\r\n\r\n") == std::string::npos) {
            const ssize_t n = ::recv(sp[1], buf, sizeof(buf), 0);
            CHECK(n > 0);
            stream_data.append(buf, static_cast<size_t>(n));
        }
        CHECK(stream_data.find("200 OK") != std::string::npos);
        CHECK(stream_data.find("multipart/x-mixed-replace; boundary=frame") != std::string::npos);
        CHECK(stream_data.find("Cross-Origin-Resource-Policy: same-site\r\n") != std::string::npos);
        CHECK(stream_data.find("Access-Control-Allow-Origin: http://localhost:8787\r\n") != std::string::npos);

        const std::vector<uint8_t> jpg1 = {0xFF, 0xD8, 0x11, 0x22, 0xFF, 0xD9};
        const std::vector<uint8_t> jpg2 = {0xFF, 0xD8, 0x33, 0x44, 0x55, 0xFF, 0xD9};
        const std::string exp1 =
            "--frame\r\nContent-Type: image/jpeg\r\n\r\n" +
            std::string(reinterpret_cast<const char*>(jpg1.data()), jpg1.size()) + "\r\n--frame\r\nContent-Type: image/jpeg\r\n\r\n";
        const std::string exp2 =
            "--frame\r\nContent-Type: image/jpeg\r\n\r\n" +
            std::string(reinterpret_cast<const char*>(jpg2.data()), jpg2.size()) + "\r\n--frame\r\nContent-Type: image/jpeg\r\n\r\n";

        ch.publish(jpg1);
        for (int i = 0; i < 32 && stream_data.find(exp1) == std::string::npos; ++i) {
            const ssize_t n = ::recv(sp[1], buf, sizeof(buf), 0);
            if (n <= 0) break;
            stream_data.append(buf, static_cast<size_t>(n));
        }
        CHECK(stream_data.find(exp1) != std::string::npos);

        ch.publish(jpg2);
        for (int i = 0; i < 32 && stream_data.find(exp2) == std::string::npos; ++i) {
            const ssize_t n = ::recv(sp[1], buf, sizeof(buf), 0);
            if (n <= 0) break;
            stream_data.append(buf, static_cast<size_t>(n));
        }
        CHECK(stream_data.find(exp2) != std::string::npos);

        ::close(sp[1]);
        for (int i = 0; i < 40 && ch.client_count() > 0; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
        }
        CHECK(ch.client_count() == 0);
        ch.reap_finished();
        CHECK(!ch.wants_frame());
        CHECK(ch.wait_snapshot(std::chrono::milliseconds(40)) == nullptr);
        ch.close_all();
    }

    // (b) Stalled-peer wake_fd cancellation
    {
        MjpegChannel ch;
        ch.reset();
        int sp[2]{-1, -1};
        CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sp) == 0);
        int small_buf = 4096;
        ::setsockopt(sp[0], SOL_SOCKET, SO_SNDBUF, &small_buf, sizeof(small_buf));
        ::setsockopt(sp[1], SOL_SOCKET, SO_RCVBUF, &small_buf, sizeof(small_buf));

        int efd = ::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
        CHECK(efd >= 0);

        CHECK(ch.attach_stream(sp[0], "", efd) == MjpegChannel::AttachResult::Attached);
        CHECK(ch.client_count() == 1);

        std::vector<uint8_t> big_jpg(256 * 1024, 0xAB);
        ch.publish(big_jpg);
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        CHECK(ch.client_count() == 1);

        const auto t0 = std::chrono::steady_clock::now();
        const uint64_t one = 1;
        CHECK(::write(efd, &one, sizeof(one)) == static_cast<ssize_t>(sizeof(one)));
        for (int i = 0; i < 50 && ch.client_count() > 0; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        const auto dt_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                               std::chrono::steady_clock::now() - t0)
                               .count();
        CHECK(ch.client_count() == 0);
        CHECK(dt_ms < 500);
        ch.reap_finished();
        ch.close_all();
        ::close(efd);
        ::close(sp[1]);
    }

    // (c) Snapshot freshness, concurrent sibling waiter races, idle-frame reclamation,
    //     client cap (12), and close_all() / reset() lifecycle
    {
        MjpegChannel ch;
        ch.reset();

        const std::vector<uint8_t> f_idle = {0xFF, 0xD8, 0x01, 0xFF, 0xD9};
        ch.publish(f_idle);
        auto s1 = ch.wait_snapshot(std::chrono::milliseconds(50));
        CHECK(s1 != nullptr && *s1 == f_idle);
        CHECK(ch.wait_snapshot(std::chrono::milliseconds(40)) == nullptr);

        ch.publish(f_idle);
        std::this_thread::sleep_for(std::chrono::milliseconds(530));
        ch.reap_finished();
        CHECK(ch.wait_snapshot(std::chrono::milliseconds(40)) == nullptr);

        std::shared_ptr<const std::vector<uint8_t>> w1;
        std::shared_ptr<const std::vector<uint8_t>> w2;
        std::atomic<int> entered{0};
        std::thread t1([&]() {
            entered.fetch_add(1, std::memory_order_release);
            w1 = ch.wait_snapshot(std::chrono::milliseconds(500));
        });
        std::thread t2([&]() {
            entered.fetch_add(1, std::memory_order_release);
            w2 = ch.wait_snapshot(std::chrono::milliseconds(500));
        });
        for (int i = 0; i < 40 && (entered.load(std::memory_order_acquire) < 2 || !ch.wants_frame()); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        CHECK(ch.wants_frame());
        const std::vector<uint8_t> f_race = {0xFF, 0xD8, 0x77, 0x88, 0xFF, 0xD9};
        ch.publish(f_race);
        t1.join();
        t2.join();
        CHECK(w1 != nullptr && *w1 == f_race);
        CHECK(w2 != nullptr && *w2 == f_race);
        CHECK(!ch.wants_frame());

        std::shared_ptr<const std::vector<uint8_t>> w_closed;
        const auto tc0 = std::chrono::steady_clock::now();
        std::thread t_wait([&]() { w_closed = ch.wait_snapshot(std::chrono::milliseconds(2000)); });
        for (int i = 0; i < 40 && !ch.wants_frame(); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        ch.close_all();
        t_wait.join();
        const auto close_wake_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                       std::chrono::steady_clock::now() - tc0)
                                       .count();
        CHECK(w_closed == nullptr);
        CHECK(close_wake_ms < 500);

        int sp_rej[2]{-1, -1};
        CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sp_rej) == 0);
        CHECK(ch.attach_stream(sp_rej[0], "") == MjpegChannel::AttachResult::Closed);
        ::close(sp_rej[0]);
        ::close(sp_rej[1]);

        ch.reset();
        std::vector<int> peer_fds;
        peer_fds.reserve(12);
        for (int i = 0; i < 12; ++i) {
            int p[2]{-1, -1};
            CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, p) == 0);
            CHECK(ch.attach_stream(p[0], "") == MjpegChannel::AttachResult::Attached);
            peer_fds.push_back(p[1]);
        }
        CHECK(ch.client_count() == 12);
        int extra[2]{-1, -1};
        CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, extra) == 0);
        CHECK(ch.attach_stream(extra[0], "") == MjpegChannel::AttachResult::TooManyClients);
        ::close(extra[0]);
        ::close(extra[1]);

        ch.close_all();
        CHECK(ch.client_count() == 0);
        for (int pfd : peer_fds) ::close(pfd);
    }

    // (d) publish({}) no-op: does not wake a blocked snapshot waiter or emit a 0-byte frame part
    {
        MjpegChannel ch;
        ch.reset();

        int sp[2]{-1, -1};
        CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sp) == 0);
        ScopedFd peer_fd(sp[1]);
        timeval tv{1, 0};
        ::setsockopt(peer_fd.get(), SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

        CHECK(ch.attach_stream(sp[0], "") == MjpegChannel::AttachResult::Attached);
        std::string stream_data;
        char buf[2048];
        while (stream_data.find("\r\n\r\n") == std::string::npos) {
            const ssize_t n = ::recv(peer_fd.get(), buf, sizeof(buf), 0);
            CHECK(n > 0);
            stream_data.append(buf, static_cast<size_t>(n));
        }

        std::shared_ptr<const std::vector<uint8_t>> snap;
        std::atomic<bool> waiter_entered{false};
        long long waiter_ms = 0;
        std::thread t_snap([&]() {
            waiter_entered.store(true, std::memory_order_release);
            const auto t0 = std::chrono::steady_clock::now();
            snap = ch.wait_snapshot(std::chrono::milliseconds(120));
            waiter_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - t0)
                            .count();
        });
        for (int i = 0; i < 40 && !waiter_entered.load(std::memory_order_acquire); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(15));

        ch.publish({});
        t_snap.join();
        CHECK(snap == nullptr);
        CHECK(waiter_ms >= 90);

        pollfd pfd{};
        pfd.fd = peer_fd.get();
        pfd.events = POLLIN;
        CHECK(::poll(&pfd, 1, 30) == 0);

        const std::vector<uint8_t> valid_jpg = {0xFF, 0xD8, 0xAA, 0xBB, 0xFF, 0xD9};
        const std::string exp_valid =
            "--frame\r\nContent-Type: image/jpeg\r\n\r\n" +
            std::string(reinterpret_cast<const char*>(valid_jpg.data()), valid_jpg.size()) + "\r\n--frame\r\nContent-Type: image/jpeg\r\n\r\n";
        ch.publish(valid_jpg);
        for (int i = 0; i < 32 && stream_data.find(exp_valid) == std::string::npos; ++i) {
            const ssize_t n = ::recv(peer_fd.get(), buf, sizeof(buf), 0);
            if (n <= 0) break;
            stream_data.append(buf, static_cast<size_t>(n));
        }
        const size_t hdr_end = stream_data.find("\r\n\r\n");
        CHECK(hdr_end != std::string::npos);
        CHECK(stream_data.find("Content-Length: 0") == std::string::npos);
        CHECK(stream_data.substr(hdr_end + 4) == exp_valid);

        ch.close_all();
        CHECK(ch.client_count() == 0);
    }

    // (e) attach_stream() with pre-closed peer: immediate worker exit, clean reap_finished(), zero FD leaks
    {
        const size_t fds_sub = count_open_fds();
        MjpegChannel ch;
        ch.reset();

        int sp[2]{-1, -1};
        CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sp) == 0);
        ::close(sp[1]);

        const auto t0 = std::chrono::steady_clock::now();
        CHECK(ch.attach_stream(sp[0], "") == MjpegChannel::AttachResult::Attached);
        for (int i = 0; i < 50 && ch.client_count() > 0; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        const auto exit_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                 std::chrono::steady_clock::now() - t0)
                                 .count();
        CHECK(ch.client_count() == 0);
        CHECK(exit_ms < 500);

        for (int i = 0; i < 20 && count_open_fds() != fds_sub; ++i) {
            ch.reap_finished();
            if (count_open_fds() != fds_sub) {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
        }
        CHECK(count_open_fds() == fds_sub);
        CHECK(!ch.wants_frame());
        ch.close_all();
    }

    // (f) Non-loopback origin omits Access-Control-Allow-Origin while preserving CORP/Vary/nosniff
    {
        MjpegChannel ch;
        ch.reset();

        int sp[2]{-1, -1};
        CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sp) == 0);
        ScopedFd peer_fd(sp[1]);
        timeval tv{1, 0};
        ::setsockopt(peer_fd.get(), SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

        CHECK(ch.attach_stream(sp[0], "https://evil.example") == MjpegChannel::AttachResult::Attached);
        std::string hdrs;
        char buf[2048];
        while (hdrs.find("\r\n\r\n") == std::string::npos) {
            const ssize_t n = ::recv(peer_fd.get(), buf, sizeof(buf), 0);
            CHECK(n > 0);
            hdrs.append(buf, static_cast<size_t>(n));
        }
        CHECK(hdrs.find("200 OK") != std::string::npos);
        CHECK(hdrs.find("Access-Control-Allow-Origin:") == std::string::npos);
        CHECK(hdrs.find("Cross-Origin-Resource-Policy: same-site\r\n") != std::string::npos);
        CHECK(hdrs.find("Vary: Origin\r\n") != std::string::npos);
        CHECK(hdrs.find("X-Content-Type-Options: nosniff\r\n") != std::string::npos);

        ch.close_all();
        CHECK(ch.client_count() == 0);
    }

    // (g) Simultaneously disconnecting all 12 (kMaxMjpegClients) clients and reaping in one call
    {
        const size_t fds_sub = count_open_fds();
        MjpegChannel ch;
        ch.reset();

        std::vector<int> peer_fds;
        peer_fds.reserve(12);
        timeval tv{1, 0};
        for (int i = 0; i < 12; ++i) {
            int sp[2]{-1, -1};
            CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sp) == 0);
            ::setsockopt(sp[1], SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
            CHECK(ch.attach_stream(sp[0], "") == MjpegChannel::AttachResult::Attached);
            peer_fds.push_back(sp[1]);
        }
        CHECK(ch.client_count() == 12);

        char buf[2048];
        for (int pfd : peer_fds) {
            std::string hdrs;
            while (hdrs.find("\r\n\r\n") == std::string::npos) {
                const ssize_t n = ::recv(pfd, buf, sizeof(buf), 0);
                CHECK(n > 0);
                hdrs.append(buf, static_cast<size_t>(n));
            }
        }

        for (int pfd : peer_fds) {
            ::close(pfd);
        }
        peer_fds.clear();

        for (int i = 0; i < 100 && ch.client_count() > 0; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        CHECK(ch.client_count() == 0);
        // Allow all 12 workers to complete ScopeExit::done.store(true) before the single reap call.
        std::this_thread::sleep_for(std::chrono::milliseconds(50));

        ch.reap_finished();
        CHECK(count_open_fds() == fds_sub);
        CHECK(!ch.wants_frame());

        for (int i = 0; i < 12; ++i) {
            int sp[2]{-1, -1};
            CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sp) == 0);
            CHECK(ch.attach_stream(sp[0], "") == MjpegChannel::AttachResult::Attached);
            peer_fds.push_back(sp[1]);
        }
        CHECK(ch.client_count() == 12);

        ch.close_all();
        CHECK(ch.client_count() == 0);
        for (int pfd : peer_fds) ::close(pfd);
        CHECK(count_open_fds() == fds_sub);
    }

    CHECK(count_open_fds() == fds_before);
}

} // namespace

int main() {
    test_http_protocol_helpers();
    test_embedded_web_overlay_and_svg_contracts();
    test_svg_file_writer_and_path_validation();
    test_socket_io_primitives();
    test_sse_channel_unit();
    test_mjpeg_channel_unit();

    std::cout << "All fast server unit tests passed!\n";
    return 0;
}
