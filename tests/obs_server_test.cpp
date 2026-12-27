#include "server/obs_server.hpp"
#include "test_http_helpers.hpp"

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <netinet/tcp.h>
#include <poll.h>
#include <string>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

using namespace ofe;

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

void test_start_validation() {
    ObsServer srv;
    ServerConfig bad{};
    std::string err;
    bad.port = 0;
    CHECK(!srv.start(bad, err) && !err.empty());
    bad.port = -5;
    CHECK(!srv.start(bad, err) && !err.empty());
    bad.port = 65536;
    CHECK(!srv.start(bad, err) && !err.empty());

    ServerConfig bad_host{};
    bad_host.host = "not.an.ipv4";
    bad_host.port = 19500;
    CHECK(!srv.start(bad_host, err) && !err.empty());

    ServerConfig nul_host{};
    nul_host.host = std::string("127.0.0.1\0extra", 15);
    nul_host.port = 19500;
    err.clear();
    CHECK(!srv.start(nul_host, err) && !err.empty());
}

void test_http_framing_methods_security_and_snapshot() {
    ObsServer srv;
    ServerConfig scfg;
    scfg.emotion_enabled = true;
    scfg.camera_enabled = true;
    scfg.auto_frame_enabled = true;
    scfg.reactions_enabled = true;
    const int port = start_test_server(srv, scfg, 19100);
    CHECK(srv.base_url() == "http://127.0.0.1:" + std::to_string(port) + "/");

    // Split-packet request across multiple TCP writes
    {
        int fd = connect_local(port);
        CHECK(fd >= 0);
        const char* parts[] = {"GET /hea", "lth HTTP", "/1.1\r\nHost: 127.0.0.1\r\n", "\r\n"};
        for (const char* p : parts) {
            CHECK(::send(fd, p, std::strlen(p), MSG_NOSIGNAL) == static_cast<ssize_t>(std::strlen(p)));
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        std::string resp;
        char buf[2048];
        while (true) {
            const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
            if (n <= 0) break;
            resp.append(buf, static_cast<size_t>(n));
        }
        ::close(fd);
        CHECK(resp.find("200 OK") != std::string::npos);
        CHECK(resp.find("X-Content-Type-Options: nosniff") != std::string::npos);
        CHECK(resp.find("Vary: Origin") != std::string::npos);
        CHECK(resp.find("Access-Control-Allow-Origin:") == std::string::npos);
    }

    // Malformed request -> 400 (bad version, control char, empty \r\n\r\n, truncated half-closed,
    // bare LF, bare CR, obs-fold, whitespace before ':', CTL/NUL)
    {
        const std::string r1 = raw_http_request(port, "GET /health HTTP/9.9\r\nHost: 127.0.0.1\r\n\r\n");
        CHECK(r1.find("400 Bad Request") != std::string::npos);
        const std::string r2 = raw_http_request(port, "GET /bad\x01 HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        CHECK(r2.find("400 Bad Request") != std::string::npos);
        const std::string r_empty = raw_http_request(port, "\r\n\r\n");
        CHECK(r_empty.find("400 Bad Request") != std::string::npos);
        const std::string r_trunc = raw_http_request(port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1", true);
        CHECK(r_trunc.find("400 Bad Request") != std::string::npos);
        const std::string r_bare_lf_trunc =
            raw_http_request(port, "GET /health HTTP/1.1\nHost: 127.0.0.1\n\n", true);
        CHECK(r_bare_lf_trunc.find("400 Bad Request") != std::string::npos);
        const std::string r_bare_lf_req =
            raw_http_request(port, "GET /health HTTP/1.1\nHost: 127.0.0.1\r\n\r\n");
        CHECK(r_bare_lf_req.find("400 Bad Request") != std::string::npos);
        const std::string r_bare_lf_hdr =
            raw_http_request(port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\nX-Foo: bar\r\n\r\n");
        CHECK(r_bare_lf_hdr.find("400 Bad Request") != std::string::npos);
        const std::string r_bare_cr =
            raw_http_request(port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\rX-Smug: 1\r\n\r\n");
        CHECK(r_bare_cr.find("400 Bad Request") != std::string::npos);
        const std::string r_obs_sp =
            raw_http_request(port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n continued\r\n\r\n");
        CHECK(r_obs_sp.find("400 Bad Request") != std::string::npos);
        const std::string r_obs_tab =
            raw_http_request(port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\tcontinued\r\n\r\n");
        CHECK(r_obs_tab.find("400 Bad Request") != std::string::npos);
        const std::string r_ws_colon =
            raw_http_request(port, "GET /health HTTP/1.1\r\nHost : 127.0.0.1\r\n\r\n");
        CHECK(r_ws_colon.find("400 Bad Request") != std::string::npos);
        const std::string r_ctl =
            raw_http_request(port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Bad: a\x01" "b\r\n\r\n");
        CHECK(r_ctl.find("400 Bad Request") != std::string::npos);
        const std::string r_del =
            raw_http_request(port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Bad: a\x7f" "b\r\n\r\n");
        CHECK(r_del.find("400 Bad Request") != std::string::npos);
        const std::string r_nul = raw_http_request(
            port, std::string("GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Bad: a") + '\0' + "b\r\n\r\n");
        CHECK(r_nul.find("400 Bad Request") != std::string::npos);

        // HTAB (0x09) inside field values remains valid per RFC 9110
        const std::string r_htab_ok =
            raw_http_request(port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Tab: a\tb\r\n\r\n");
        CHECK(r_htab_ok.find("200 OK") != std::string::npos);
    }

    // Exact 8192-byte vs 8193-byte HTTP header boundary -> 200 OK vs 431
    {
        const std::string prefix = "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Pad: ";
        const std::string suffix = "\r\n\r\n";
        const size_t pad_exact = 8192 - prefix.size() - suffix.size();
        const std::string exact_8192 = prefix + std::string(pad_exact, 'a') + suffix;
        CHECK(exact_8192.size() == 8192);
        CHECK(raw_http_request(port, exact_8192).find("200 OK") != std::string::npos);

        const std::string over_8193 = prefix + std::string(pad_exact + 1, 'a') + suffix;
        CHECK(over_8193.size() == 8193);
        CHECK(raw_http_request(port, over_8193).find("431 Request Header Fields Too Large") != std::string::npos);

        std::string huge = "GET /health HTTP/1.1\r\nX-Pad: ";
        huge.append(9000, 'a');
        huge += "\r\n\r\n";
        const std::string r431 = raw_http_request(port, huge);
        CHECK(r431.find("431 Request Header Fields Too Large") != std::string::npos);
    }

    // CORS loopback reflection vs evil origin rejection
    {
        const std::string ok_cors = http_request(port, "GET", "/health", "Origin: http://localhost:8787\r\n");
        CHECK(ok_cors.find("200 OK") != std::string::npos);
        CHECK(ok_cors.find("Access-Control-Allow-Origin: http://localhost:8787\r\n") != std::string::npos);
        CHECK(ok_cors.find("Vary: Origin\r\n") != std::string::npos);

        const std::string ipv6_cors = http_request(port, "GET", "/health", "Origin: http://[::1]:8787\r\n");
        CHECK(ipv6_cors.find("Access-Control-Allow-Origin: http://[::1]:8787\r\n") != std::string::npos);

        const std::string bad_cors = http_request(port, "GET", "/health", "Origin: https://evil.example\r\n");
        CHECK(bad_cors.find("200 OK") != std::string::npos);
        CHECK(bad_cors.find("Access-Control-Allow-Origin:") == std::string::npos);

        const std::string dup_cors = http_request(
            port, "GET", "/health", "Origin: http://localhost:8787\r\nOrigin: http://evil.example\r\n");
        CHECK(dup_cors.find("200 OK") != std::string::npos);
        CHECK(dup_cors.find("Access-Control-Allow-Origin:") == std::string::npos);
    }

    // OPTIONS preflight returns 204 with zero side effects
    {
        const std::string opt = http_request(port, "OPTIONS", "/api/calibrate", "Origin: http://127.0.0.1:8787\r\n");
        CHECK(opt.find("204 No Content") != std::string::npos);
        CHECK(opt.find("Allow: GET, POST, OPTIONS\r\n") != std::string::npos);
        CHECK(opt.find("Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n") != std::string::npos);
        CHECK(opt.find("Access-Control-Allow-Origin: http://127.0.0.1:8787\r\n") != std::string::npos);
        CHECK(!srv.take_calibrate_request());

        const std::string opt_evil = http_request(port, "OPTIONS", "/api/calibrate/reset",
                                                  "Origin: https://evil.example\r\n");
        CHECK(opt_evil.find("204 No Content") != std::string::npos);
        CHECK(opt_evil.find("Access-Control-Allow-Origin:") == std::string::npos);
        CHECK(!srv.take_calibrate_reset_request());
    }

    // Mutating endpoints require POST (GET/HEAD/DELETE/PUT -> 405 Allow: POST, zero side effects)
    {
        const std::string m1 = http_request(port, "GET", "/api/framing/reset");
        CHECK(m1.find("405 Method Not Allowed") != std::string::npos);
        CHECK(m1.find("Allow: POST\r\n") != std::string::npos);
        CHECK(!srv.take_framing_reset_request());

        const std::string m2 = http_request(port, "GET", "/api/calibrate");
        CHECK(m2.find("405 Method Not Allowed") != std::string::npos);
        CHECK(m2.find("Allow: POST\r\n") != std::string::npos);
        CHECK(!srv.take_calibrate_request());

        const std::string m3 = http_request(port, "GET", "/api/calibrate/reset");
        CHECK(m3.find("405 Method Not Allowed") != std::string::npos);
        CHECK(m3.find("Allow: POST\r\n") != std::string::npos);
        CHECK(!srv.take_calibrate_reset_request());

        const std::string m4 = http_request(port, "GET", "/api/reactions/trigger?name=hearts");
        CHECK(m4.find("405 Method Not Allowed") != std::string::npos);
        CHECK(m4.find("Allow: POST\r\n") != std::string::npos);
        CHECK(srv.take_manual_reaction_request() == ReactionKind::None);

        const std::string h_post = http_request(port, "HEAD", "/api/calibrate/reset");
        CHECK(h_post.find("405 Method Not Allowed") != std::string::npos);
        CHECK(!srv.take_calibrate_reset_request());

        // DELETE and PUT return 405 across read, streaming, and POST routes with zero side effects
        for (const char* meth : {"DELETE", "PUT"}) {
            for (const char* rp : {"/health", "/camera", "/emoji/Happiness.svg", "/snapshot.jpg"}) {
                const std::string r = http_request(port, meth, rp);
                CHECK(r.find("405 Method Not Allowed") != std::string::npos);
                CHECK(r.find("Allow: GET, HEAD\r\n") != std::string::npos);
            }
            for (const char* sp : {"/video", "/api/emotion/events"}) {
                const std::string r = http_request(port, meth, sp);
                CHECK(r.find("405 Method Not Allowed") != std::string::npos);
                CHECK(r.find("Allow: GET\r\n") != std::string::npos);
            }
            for (const char* pp : {"/api/calibrate", "/api/calibrate/reset", "/api/framing/reset",
                                   "/api/reactions/trigger?name=hearts"}) {
                const std::string r = http_request(port, meth, pp);
                CHECK(r.find("405 Method Not Allowed") != std::string::npos);
                CHECK(r.find("Allow: POST\r\n") != std::string::npos);
            }
        }
        CHECK(!srv.take_calibrate_request());
        CHECK(!srv.take_calibrate_reset_request());
        CHECK(!srv.take_framing_reset_request());
        CHECK(srv.take_manual_reaction_request() == ReactionKind::None);
        CHECK(srv.video_client_count() == 0 && srv.sse_client_count() == 0);

        // POST /api/calibrate and /api/calibrate/reset latch once
        const std::string cal = http_request(port, "POST", "/api/calibrate");
        CHECK(cal.find("200 OK") != std::string::npos && cal.find("\"action\":\"calibrate\"") != std::string::npos);
        CHECK(srv.take_calibrate_request());
        CHECK(!srv.take_calibrate_request());

        const std::string cal_rst = http_request(port, "POST", "/api/calibrate/reset");
        CHECK(cal_rst.find("200 OK") != std::string::npos && cal_rst.find("\"action\":\"reset\"") != std::string::npos);
        CHECK(srv.take_calibrate_reset_request());
        CHECK(!srv.take_calibrate_reset_request());

        // The last of two quick requests wins, in either order
        http_request(port, "POST", "/api/calibrate/reset");
        http_request(port, "POST", "/api/calibrate");
        CHECK(srv.take_calibrate_request() && !srv.take_calibrate_reset_request());
        http_request(port, "POST", "/api/calibrate");
        http_request(port, "POST", "/api/calibrate/reset");
        CHECK(!srv.take_calibrate_request() && srv.take_calibrate_reset_request());

        // Exact query param matching on POST /api/reactions/trigger
        const std::string bad_param = http_request(port, "POST", "/api/reactions/trigger?foo_name=hearts");
        CHECK(bad_param.find("400 Bad Request") != std::string::npos);
        CHECK(srv.take_manual_reaction_request() == ReactionKind::None);

        const std::string good_param = http_request(port, "POST", "/api/reactions/trigger?username=foo&name=hearts");
        CHECK(good_param.find("200 OK") != std::string::npos);
        CHECK(srv.take_manual_reaction_request() == ReactionKind::Hearts);
    }

    // Non-streaming read routes allow GET and body-less HEAD, reject POST
    {
        const std::string post_health = http_request(port, "POST", "/health");
        CHECK(post_health.find("405 Method Not Allowed") != std::string::npos);

        for (const char* path : {"/health", "/api/status", "/mask", "/camera", "/emotion",
                                 "/reactions", "/emoji/Happiness.svg", "/api/framing/state",
                                 "/api/emotion/state", "/api/reactions/state"}) {
            const std::string h = http_request(port, "HEAD", path);
            CHECK(h.find("200 OK") != std::string::npos);
            const size_t sep = h.find("\r\n\r\n");
            CHECK(sep != std::string::npos && sep + 4 == h.size());
        }
    }

    // Streaming routes reject HEAD/POST without spawning MJPEG or SSE
    {
        for (const char* spath : {"/video", "/stream", "/camera.mjpg",
                                  "/api/emotion/events", "/api/framing/events",
                                  "/api/reactions/events", "/events"}) {
            const std::string h = http_request(port, "HEAD", spath);
            CHECK(h.find("405 Method Not Allowed") != std::string::npos);
            CHECK(h.find("Allow: GET\r\n") != std::string::npos);
            const size_t sep = h.find("\r\n\r\n");
            CHECK(sep != std::string::npos && sep + 4 == h.size());
        }
        CHECK(srv.video_client_count() == 0);
        CHECK(!srv.wants_video_frame());
        CHECK(srv.sse_client_count() == 0);
    }

    // /emoji/<name>.svg for all 8 emotions + unknown fallback + 404 routes + CSP/XFO/Referrer/CORP headers
    {
        const std::string expected_page_csp =
            "Content-Security-Policy: default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
            "img-src 'self'; connect-src 'self'; object-src 'none'; base-uri 'none'; form-action 'none'; "
            "frame-ancestors 'self'\r\n";
        for (const char* page : {"/", "/emotion", "/camera", "/reactions", "/mask"}) {
            const std::string p = http_request(port, "HEAD", page);
            CHECK(p.find("200 OK") != std::string::npos);
            CHECK(p.find(expected_page_csp) != std::string::npos);
            CHECK(p.find("X-Frame-Options: SAMEORIGIN\r\n") != std::string::npos);
            CHECK(p.find("Referrer-Policy: no-referrer\r\n") != std::string::npos);
        }
        // /all runs no script and may only embed this server's own pages
        const std::string all_page = http_request(port, "GET", "/all");
        CHECK(all_page.find("200 OK") != std::string::npos);
        CHECK(all_page.find("Content-Security-Policy: default-src 'none'; style-src 'unsafe-inline'; "
                            "frame-src 'self'; base-uri 'none'; form-action 'none'; "
                            "frame-ancestors 'self'\r\n") != std::string::npos);
        CHECK(all_page.find("X-Frame-Options: SAMEORIGIN\r\n") != std::string::npos);
        CHECK(all_page.find("<script") == std::string::npos);
        // The /camera page inside sets the stage's ratio
        CHECK(all_page.find("<main id=\"all-stage\">") != std::string::npos);
        CHECK(all_page.find("aspect-ratio: var(--ratio)") != std::string::npos);
        CHECK(http_request(port, "GET", "/camera").find("setProperty(\"--ratio\"") != std::string::npos);
        for (const char* embedded : {"\"/camera?", "\"/emotion?", "\"/reactions?framed=1"}) {
            CHECK(all_page.find(embedded) != std::string::npos);
        }
        for (const char* state_path : {"/api/framing/state", "/api/reactions/state",
                                       "/api/emotion/state", "/api/state"}) {
            const std::string st_resp = http_request(port, "GET", state_path);
            CHECK(st_resp.find("200 OK") != std::string::npos);
            CHECK(st_resp.find("Cross-Origin-Resource-Policy: same-site\r\n") != std::string::npos);
        }
        for (const char* open_path : {"/health", "/api/status"}) {
            const std::string op_resp = http_request(port, "GET", open_path);
            CHECK(op_resp.find("200 OK") != std::string::npos);
            CHECK(op_resp.find("Cross-Origin-Resource-Policy:") == std::string::npos);
        }

        const std::string expected_svg_csp =
            "Content-Security-Policy: default-src 'none'; style-src 'unsafe-inline'; "
            "base-uri 'none'; form-action 'none'; frame-ancestors 'self'\r\n";
        for (const char* emo_name : kEmotionNames) {
            const std::string svg_resp = http_request(port, "GET", std::string("/emoji/") + emo_name + ".svg");
            CHECK(svg_resp.find("200 OK") != std::string::npos);
            CHECK(svg_resp.find("Content-Type: image/svg+xml") != std::string::npos);
            CHECK(svg_resp.find("X-Content-Type-Options: nosniff\r\n") != std::string::npos);
            CHECK(svg_resp.find(expected_svg_csp) != std::string::npos);
            CHECK(svg_resp.find("X-Frame-Options: SAMEORIGIN\r\n") != std::string::npos);
            CHECK(svg_resp.find("Referrer-Policy: no-referrer\r\n") != std::string::npos);
            CHECK(svg_resp.find("Cross-Origin-Resource-Policy:") == std::string::npos);
            CHECK(svg_resp.find("<svg") != std::string::npos);
        }
        CHECK(http_request(port, "GET", "/emoji/UnknownMood.svg").find("<svg") != std::string::npos);
        const std::string art = http_request(port, "GET", "/emoji/art.json");
        CHECK(art.find("200 OK") != std::string::npos);
        CHECK(art.find("Content-Type: application/json") != std::string::npos);
        CHECK(art.find("\"faces\":{\"Anger\":") != std::string::npos && art.find("\"outlines\":[[") != std::string::npos);
        CHECK(http_request(port, "GET", "/emoji/.svg").find("404 Not Found") != std::string::npos);
        CHECK(http_request(port, "GET", "/no-such-route").find("404 Not Found") != std::string::npos);
    }

    // Cross-Origin-Resource-Policy: same-site on /snapshot.jpg (GET + HEAD) and /video
    {
        const auto t0 = std::chrono::steady_clock::now();
        const std::string snap503 = http_request(port, "GET", "/snapshot.jpg");
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - t0)
                            .count();
        CHECK(snap503.find("503 Service Unavailable") != std::string::npos);
        CHECK(snap503.find("Cross-Origin-Resource-Policy: same-site\r\n") != std::string::npos);
        CHECK(snap503.find("X-Content-Type-Options: nosniff\r\n") != std::string::npos);
        CHECK(ms >= 350);

        const std::string head_snap503 = http_request(port, "HEAD", "/snapshot.jpg");
        CHECK(head_snap503.find("503 Service Unavailable") != std::string::npos);
        CHECK(head_snap503.find("Cross-Origin-Resource-Policy: same-site\r\n") != std::string::npos);
        const size_t h503_sep = head_snap503.find("\r\n\r\n");
        CHECK(h503_sep != std::string::npos && h503_sep + 4 == head_snap503.size());

        const std::string head_snap403 = http_request(port, "HEAD", "/snapshot.jpg",
                                                      "Origin: http://evil.example\r\n");
        CHECK(head_snap403.find("403 Forbidden") != std::string::npos);
        const size_t h403_sep = head_snap403.find("\r\n\r\n");
        CHECK(h403_sep != std::string::npos && h403_sep + 4 == head_snap403.size());

        // Empty publish_video({}) is a no-op and must not wake /snapshot.jpg with an empty frame
        {
            std::string snap_empty;
            std::thread waiter([&]() { snap_empty = http_request(port, "GET", "/snapshot.jpg"); });
            for (int i = 0; i < 40 && !srv.wants_video_frame(); ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
            CHECK(srv.wants_video_frame());
            srv.publish_video({});
            waiter.join();
            CHECK(snap_empty.find("503 Service Unavailable") != std::string::npos);
            CHECK(!srv.wants_video_frame());
        }

        // GET /snapshot.jpg and HEAD /snapshot.jpg wake immediately when publish_video arrives
        const std::vector<uint8_t> fake_jpg = {0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 0xFF, 0xD9};
        {
            std::string snap200;
            std::thread waiter([&]() { snap200 = http_request(port, "GET", "/snapshot.jpg"); });
            for (int i = 0; i < 40 && !srv.wants_video_frame(); ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
            CHECK(srv.wants_video_frame());
            srv.publish_video(fake_jpg);
            waiter.join();
            CHECK(snap200.find("200 OK") != std::string::npos);
            CHECK(snap200.find("Content-Type: image/jpeg\r\n") != std::string::npos);
            CHECK(snap200.find("Cross-Origin-Resource-Policy: same-site\r\n") != std::string::npos);
        }
        {
            std::string head_snap200;
            std::thread waiter([&]() { head_snap200 = http_request(port, "HEAD", "/snapshot.jpg"); });
            for (int i = 0; i < 40 && !srv.wants_video_frame(); ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
            CHECK(srv.wants_video_frame());
            srv.publish_video(fake_jpg);
            waiter.join();
            CHECK(head_snap200.find("200 OK") != std::string::npos);
            CHECK(head_snap200.find("Content-Type: image/jpeg\r\n") != std::string::npos);
            CHECK(head_snap200.find("Content-Length: " + std::to_string(fake_jpg.size()) + "\r\n") !=
                  std::string::npos);
            CHECK(head_snap200.find("Cross-Origin-Resource-Policy: same-site\r\n") != std::string::npos);
            const size_t h200_sep = head_snap200.find("\r\n\r\n");
            CHECK(h200_sep != std::string::npos && h200_sep + 4 == head_snap200.size());
        }

        int vfd = connect_local(port);
        CHECK(vfd >= 0);
        const std::string vreq = "GET /video HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: http://localhost:8787\r\n\r\n";
        CHECK(::send(vfd, vreq.data(), vreq.size(), MSG_NOSIGNAL) == static_cast<ssize_t>(vreq.size()));
        std::string vhdr;
        char vbuf[1024];
        const ssize_t vn = ::recv(vfd, vbuf, sizeof(vbuf), 0);
        CHECK(vn > 0);
        vhdr.assign(vbuf, static_cast<size_t>(vn));
        CHECK(vhdr.find("200 OK") != std::string::npos);
        CHECK(vhdr.find("Cross-Origin-Resource-Policy: same-site\r\n") != std::string::npos);
        CHECK(vhdr.find("X-Content-Type-Options: nosniff\r\n") != std::string::npos);
        CHECK(vhdr.find("Access-Control-Allow-Origin: http://localhost:8787\r\n") != std::string::npos);
        ::close(vfd);
    }

    // Head-of-line blocking immunity: idle TCP preconnect + /snapshot.jpg wait must NOT block /health
    {
        int idle1 = connect_local(port);
        int idle2 = connect_local(port);
        CHECK(idle1 >= 0 && idle2 >= 0);

        std::thread snap_waiter([&]() {
            (void)http_request(port, "GET", "/snapshot.jpg");
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(30));

        const auto t0 = std::chrono::steady_clock::now();
        const std::string health = http_request(port, "GET", "/health");
        const auto dt_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                               std::chrono::steady_clock::now() - t0)
                               .count();
        CHECK(health.find("200 OK") != std::string::npos);
        CHECK(dt_ms < 250);

        snap_waiter.join();

        const auto s0 = std::chrono::steady_clock::now();
        srv.stop();
        const auto stop_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                 std::chrono::steady_clock::now() - s0)
                                 .count();
        CHECK(stop_ms < 400);
        ::close(idle1);
        ::close(idle2);
    }
}

void test_sse_live_broadcast_eviction_and_stalls() {
    ObsServer srv;
    ServerConfig scfg;
    const int port = start_test_server(srv, scfg, 19150);

    auto open_sse = [&](const std::string& path) -> int {
        int fd = connect_local(port);
        CHECK(fd >= 0);
        const std::string r = "GET " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: http://localhost:8787\r\n\r\n";
        CHECK(::send(fd, r.data(), r.size(), MSG_NOSIGNAL) == static_cast<ssize_t>(r.size()));
        return fd;
    };

    int sfd = open_sse("/api/emotion/events");
    int frm_fd = open_sse("/api/framing/events");
    int rct_fd = open_sse("/api/reactions/events");

    const std::string first_chunk = recv_until_double_lf(sfd);
    CHECK(first_chunk.find("text/event-stream") != std::string::npos);
    CHECK(first_chunk.find("Cross-Origin-Resource-Policy: same-site\r\n") != std::string::npos);
    CHECK(first_chunk.find("Access-Control-Allow-Origin: http://localhost:8787\r\n") != std::string::npos);
    CHECK(first_chunk.find("data: {") != std::string::npos);
    const std::string frm_init = recv_until_double_lf(frm_fd);
    CHECK(frm_init.find("Cross-Origin-Resource-Policy: same-site\r\n") != std::string::npos);
    CHECK(frm_init.find("data: {") != std::string::npos);
    const std::string rct_init = recv_until_double_lf(rct_fd);
    CHECK(rct_init.find("Cross-Origin-Resource-Policy: same-site\r\n") != std::string::npos);
    CHECK(rct_init.find("data: {") != std::string::npos);
    for (int i = 0; i < 40 && srv.sse_client_count() < 3; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    CHECK(srv.sse_client_count() == 3);

    EmotionState st{};
    st.enabled = true;
    st.visible = true;
    st.emotion = "Happiness";
    st.emoji = "😄";
    st.confidence = 0.92f;
    srv.publish_emotion(st);

    FramingState fs{};
    fs.tracking = true;
    fs.zoom = 1.75f;
    srv.publish_framing(fs);

    ReactionState rs{};
    rs.active = true;
    rs.reaction = ReactionKind::Confetti;
    rs.reaction_id = "confetti";
    rs.trigger_id = 7;
    srv.publish_reaction(rs);

    CHECK(recv_until_double_lf(sfd).find("\"emotion\":\"Happiness\"") != std::string::npos);
    CHECK(recv_until_double_lf(frm_fd).find("\"zoom\":1.7500") != std::string::npos);
    CHECK(recv_until_double_lf(rct_fd).find("\"reaction\":\"confetti\"") != std::string::npos);

    // Close clients with no further publishes -> periodic accept_loop pruning must clean them up
    ::close(sfd);
    ::close(frm_fd);
    ::close(rct_fd);
    for (int i = 0; i < 40 && srv.sse_client_count() > 0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
    CHECK(srv.sse_client_count() == 0);

    // Attach eviction ordering at 32-client cap
    {
        std::vector<int> sse_fds;
        sse_fds.reserve(34);
        for (int i = 0; i < 32; ++i) {
            int fd = open_sse("/api/framing/events");
            CHECK(recv_until_double_lf(fd).find("text/event-stream") != std::string::npos);
            sse_fds.push_back(fd);
        }
        for (int i = 0; i < 40 && srv.sse_client_count() < 32; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        CHECK(srv.sse_client_count() == 32);

        int fd33 = open_sse("/api/framing/events");
        CHECK(recv_until_double_lf(fd33).find("text/event-stream") != std::string::npos);
        sse_fds.push_back(fd33);
        CHECK(srv.sse_client_count() == 32);

        char eof_buf[64];
        const ssize_t ev = ::recv(sse_fds[0], eof_buf, sizeof(eof_buf), 0);
        CHECK(ev == 0);

        FramingState f_ev{};
        f_ev.zoom = 2.25f;
        srv.publish_framing(f_ev);
        CHECK(recv_until_double_lf(fd33).find("\"zoom\":2.2500") != std::string::npos);
        CHECK(recv_until_double_lf(sse_fds[1]).find("\"zoom\":2.2500") != std::string::npos);

        // Close a middle dead slot (sse_fds[5]) BEFORE 34th attaches -> dead slot is pruned
        ::close(sse_fds[5]);
        sse_fds[5] = -1;
        std::this_thread::sleep_for(std::chrono::milliseconds(20));

        int fd34 = open_sse("/api/framing/events");
        CHECK(recv_until_double_lf(fd34).find("text/event-stream") != std::string::npos);
        sse_fds.push_back(fd34);
        CHECK(srv.sse_client_count() == 32);

        FramingState f_keep{};
        f_keep.zoom = 2.75f;
        srv.publish_framing(f_keep);
        CHECK(recv_until_double_lf(sse_fds[1]).find("\"zoom\":2.7500") != std::string::npos);
        CHECK(recv_until_double_lf(fd34).find("\"zoom\":2.7500") != std::string::npos);

        for (int fd : sse_fds) {
            if (fd >= 0) ::close(fd);
        }
        for (int i = 0; i < 40 && srv.sse_client_count() > 0; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
        }
        CHECK(srv.sse_client_count() == 0);
    }

    // Stalled client that stops reading must be evicted after bounded EAGAIN stalls
    int stalled = connect_local(port);
    CHECK(stalled >= 0);
    int small_rcv = 4096;
    ::setsockopt(stalled, SOL_SOCKET, SO_RCVBUF, &small_rcv, sizeof(small_rcv));
    const std::string req = "GET /api/emotion/events HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: http://localhost:8787\r\n\r\n";
    CHECK(::send(stalled, req.data(), req.size(), MSG_NOSIGNAL) == static_cast<ssize_t>(req.size()));
    for (int i = 0; i < 40 && srv.sse_client_count() == 0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    CHECK(srv.sse_client_count() == 1);

    EmotionState flood = st;
    flood.emotion = std::string(1024, 'H');
    for (int i = 0; i < 4000 && srv.sse_client_count() > 0; ++i) {
        flood.confidence = 0.5f + 0.0001f * static_cast<float>(i % 1000);
        srv.publish_emotion(flood);
    }
    CHECK(srv.sse_client_count() == 0);
    ::close(stalled);

    srv.stop();
}

void test_mjpeg_live_cap_reaping_and_restart_stress() {
    ObsServer srv;
    ServerConfig scfg;
    scfg.camera_enabled = true;
    const int port = start_test_server(srv, scfg, 19200);

    std::vector<int> clients;
    const std::string vreq = "GET /video HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
    for (int i = 0; i < 12; ++i) {
        int fd = connect_local(port);
        CHECK(fd >= 0);
        CHECK(::send(fd, vreq.data(), vreq.size(), MSG_NOSIGNAL) == static_cast<ssize_t>(vreq.size()));
        clients.push_back(fd);
    }
    for (int i = 0; i < 50 && srv.video_client_count() < 12; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    CHECK(srv.video_client_count() == 12);

    // 13th client on /video or /stream must get 503 Service Unavailable with CORP without deadlock
    const std::string r503 = http_request(port, "GET", "/video");
    CHECK(r503.find("503 Service Unavailable") != std::string::npos);
    CHECK(r503.find("Cross-Origin-Resource-Policy: same-site\r\n") != std::string::npos);
    const std::string r503_stream = http_request(port, "GET", "/stream");
    CHECK(r503_stream.find("503 Service Unavailable") != std::string::npos);
    CHECK(r503_stream.find("Cross-Origin-Resource-Policy: same-site\r\n") != std::string::npos);

    // Publish a frame and verify scatter-gather MJPEG part framing on client 0
    std::vector<uint8_t> fake_jpg = {0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 0xFF, 0xD9};
    srv.publish_video(fake_jpg);
    {
        std::string received;
        char buf[1024];
        const std::string expected_part =
            "--frame\r\nContent-Type: image/jpeg\r\n\r\n" +
            std::string(reinterpret_cast<const char*>(fake_jpg.data()), fake_jpg.size()) + "\r\n--frame\r\nContent-Type: image/jpeg\r\n\r\n";
        for (int i = 0; i < 16 && received.find(expected_part) == std::string::npos; ++i) {
            const ssize_t n = ::recv(clients[0], buf, sizeof(buf), 0);
            if (n <= 0) break;
            received.append(buf, static_cast<size_t>(n));
        }
        CHECK(received.find("200 OK") != std::string::npos);
        CHECK(received.find(expected_part) != std::string::npos);
    }

    // Live MJPEG disconnect reaping WITHOUT stopping server
    for (int fd : clients) ::close(fd);
    clients.clear();
    for (int i = 0; i < 60 && (srv.video_client_count() > 0 || srv.wants_video_frame()); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
    CHECK(srv.video_client_count() == 0);
    CHECK(!srv.wants_video_frame());

    // Stale-frame rejection on /snapshot.jpg after MJPEG disconnect
    const std::string stale_snap = http_request(port, "GET", "/snapshot.jpg");
    CHECK(stale_snap.find("503 Service Unavailable") != std::string::npos);
    CHECK(!srv.wants_video_frame());

    // Idle publish_video() freshness window: fresh (<500ms) serves 200 OK, stale (>500ms) expires to 503
    {
        srv.publish_video(fake_jpg);
        const std::string fresh_snap = http_request(port, "GET", "/snapshot.jpg");
        CHECK(fresh_snap.find("200 OK") != std::string::npos);
        CHECK(fresh_snap.find("Content-Type: image/jpeg\r\n") != std::string::npos);

        srv.publish_video(fake_jpg);
        std::this_thread::sleep_for(std::chrono::milliseconds(600));
        const std::string expired_snap = http_request(port, "GET", "/snapshot.jpg");
        CHECK(expired_snap.find("503 Service Unavailable") != std::string::npos);
    }

    // New /video client succeeds with 200 OK after live slot reaping
    {
        int fresh_fd = connect_local(port);
        CHECK(fresh_fd >= 0);
        CHECK(::send(fresh_fd, vreq.data(), vreq.size(), MSG_NOSIGNAL) == static_cast<ssize_t>(vreq.size()));
        char hbuf[1024];
        const ssize_t hn = ::recv(fresh_fd, hbuf, sizeof(hbuf), 0);
        CHECK(hn > 0);
        const std::string fresh_hdr(hbuf, static_cast<size_t>(hn));
        CHECK(fresh_hdr.find("200 OK") != std::string::npos);
        CHECK(fresh_hdr.find("multipart/x-mixed-replace") != std::string::npos);
        srv.publish_video(fake_jpg);
        srv.stop();
        ::close(fresh_fd);
        srv.publish_video(fake_jpg);
    }
    CHECK(srv.video_client_count() == 0);

    // Rapid start/stop cycles (verifies clean FD close ordering and jpeg_seq_ reset)
    for (int iter = 0; iter < 10; ++iter) {
        const int p = start_test_server(srv, scfg, 19250 + iter);
        int fd = connect_local(p);
        CHECK(fd >= 0);
        CHECK(::send(fd, vreq.data(), vreq.size(), MSG_NOSIGNAL) == static_cast<ssize_t>(vreq.size()));
        srv.publish_video(fake_jpg);
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        srv.stop();
        ::close(fd);
        CHECK(srv.video_client_count() == 0);
    }
}

// A viewer that falls behind must skip to a recent frame, not play back megabytes of queued old ones.
void test_slow_viewer_gets_recent_frames() {
    ObsServer srv;
    ServerConfig scfg;
    const int port = start_test_server(srv, scfg, 20340);

    ScopedFd viewer(connect_local(port));
    CHECK(viewer.valid());
    int small_rcv = 4096;
    ::setsockopt(viewer.get(), SOL_SOCKET, SO_RCVBUF, &small_rcv, sizeof(small_rcv));
    const std::string req = "GET /video HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
    CHECK(::send(viewer.get(), req.data(), req.size(), MSG_NOSIGNAL) == static_cast<ssize_t>(req.size()));
    for (int i = 0; i < 100 && srv.video_client_count() == 0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    CHECK(srv.video_client_count() == 1);

    constexpr size_t kFrameBytes = 64 * 1024;
    for (int i = 0; i < 100; ++i) {
        srv.publish_video(std::vector<uint8_t>(kFrameBytes, 'o'));
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    srv.publish_video(std::vector<uint8_t>(kFrameBytes, 'N'));

    size_t queued_before_newest = 0;
    std::vector<char> buf(16 * 1024);
    while (true) {
        const ssize_t n = ::recv(viewer.get(), buf.data(), buf.size(), 0);
        CHECK(n > 0);
        const std::string_view got(buf.data(), static_cast<size_t>(n));
        const size_t newest = got.find("NNNN");
        if (newest != std::string_view::npos) {
            queued_before_newest += newest;
            break;
        }
        queued_before_newest += got.size();
    }
    CHECK(queued_before_newest < 1024 * 1024);
    srv.stop();
}

void test_out_svg_live_integration() {
    // Symlink safety (CWE-59/377), 0644 mode, and restart reset
    {
        char dir_tmpl[] = "/tmp/obs_smartcam_svg_test_XXXXXX";
        char* dir_cstr = ::mkdtemp(dir_tmpl);
        CHECK(dir_cstr != nullptr);
        const std::string dir(dir_cstr);
        const std::string victim = dir + "/victim.txt";
        const std::string out_svg = dir + "/emotion.svg";
        const std::string predictable_tmp = out_svg + ".tmp";

        {
            std::ofstream ofs(victim, std::ios::binary | std::ios::trunc);
            ofs << "UNTOUCHED";
        }
        CHECK(::symlink(victim.c_str(), predictable_tmp.c_str()) == 0);
        CHECK(::symlink(victim.c_str(), out_svg.c_str()) == 0);

        ObsServer srv;
        ServerConfig scfg;
        scfg.emotion_enabled = true;
        scfg.out_svg_path = out_svg;
        (void)start_test_server(srv, scfg, 19300);

        CHECK(read_file_all(victim) == "UNTOUCHED");

        struct stat st{};
        CHECK(::lstat(out_svg.c_str(), &st) == 0);
        CHECK(S_ISREG(st.st_mode));
        CHECK((st.st_mode & 0777) == 0644);
        CHECK(read_file_all(out_svg).find("<svg") != std::string::npos);

        DIR* dp = ::opendir(dir.c_str());
        CHECK(dp != nullptr);
        while (dirent* ent = ::readdir(dp)) {
            const std::string name(ent->d_name);
            CHECK(name.rfind(".obs_smartcam_svg_", 0) != 0);
        }
        ::closedir(dp);

        CHECK(::unlink(out_svg.c_str()) == 0);
        srv.stop();
        (void)start_test_server(srv, scfg, 19310);
        CHECK(::lstat(out_svg.c_str(), &st) == 0 && S_ISREG(st.st_mode));

        EmotionState happy{};
        happy.enabled = true;
        happy.visible = true;
        happy.emotion = "Happiness";
        srv.publish_emotion(happy);
        CHECK(read_file_all(out_svg).find("<svg") != std::string::npos);

        srv.stop();

        ::unlink(out_svg.c_str());
        ::unlink(predictable_tmp.c_str());
        ::unlink(victim.c_str());
        ::rmdir(dir.c_str());
    }

    // Unwritable-dir --out-svg retry (must NOT cache last_svg_emotion_ on failure) + hidden SVG update
    {
        char dir_tmpl[] = "/tmp/obs_smartcam_srv_svg_XXXXXX";
        char* dir_cstr = ::mkdtemp(dir_tmpl);
        CHECK(dir_cstr != nullptr);
        const std::string base_dir(dir_cstr);
        const std::string sub_dir = base_dir + "/delayed";
        const std::string out_svg = sub_dir + "/current.svg";

        ObsServer srv;
        ServerConfig scfg;
        scfg.emotion_enabled = true;
        scfg.out_svg_path = out_svg;
        (void)start_test_server(srv, scfg, 19315);
        CHECK(!std::filesystem::exists(out_svg));

        EmotionState happy{};
        happy.enabled = true;
        happy.visible = true;
        happy.emotion = "Happiness";
        srv.publish_emotion(happy);
        CHECK(!std::filesystem::exists(out_svg));

        std::error_code ec;
        CHECK(std::filesystem::create_directories(sub_dir, ec));
        const std::string victim = base_dir + "/victim.txt";
        {
            std::ofstream ofs(victim, std::ios::binary | std::ios::trunc);
            ofs << "SACRED";
        }
        CHECK(::symlink(victim.c_str(), out_svg.c_str()) == 0);
        CHECK(::symlink(victim.c_str(), (out_svg + ".tmp").c_str()) == 0);

        srv.publish_emotion(happy);
        CHECK(read_file_all(victim) == "SACRED");
        struct stat st{};
        CHECK(::lstat(out_svg.c_str(), &st) == 0 && S_ISREG(st.st_mode));
        CHECK((st.st_mode & 0777) == 0644);
        const std::string happy_svg = read_file_all(out_svg);
        CHECK(happy_svg.find("<svg") != std::string::npos);

        EmotionState hidden{};
        hidden.enabled = true;
        hidden.visible = false;
        srv.publish_emotion(hidden);
        const std::string hidden_svg = read_file_all(out_svg);
        CHECK(hidden_svg.find("<svg") != std::string::npos && hidden_svg != happy_svg);

        srv.stop();
        std::filesystem::remove_all(base_dir, ec);
    }

    // Existing-directory --out-svg fails fast without creating staging temp files
    {
        char dir_tmpl[] = "/tmp/obs_smartcam_svg_dir_XXXXXX";
        char* dir_cstr = ::mkdtemp(dir_tmpl);
        CHECK(dir_cstr != nullptr);
        const std::string base_dir(dir_cstr);
        const std::string existing_dir = base_dir + "/as_dir.svg";
        std::error_code ec;
        CHECK(std::filesystem::create_directory(existing_dir, ec));

        ObsServer srv;
        ServerConfig scfg;
        scfg.emotion_enabled = true;
        scfg.out_svg_path = existing_dir;
        (void)start_test_server(srv, scfg, 19320);

        EmotionState happy{};
        happy.enabled = true;
        happy.visible = true;
        happy.emotion = "Happiness";
        for (int i = 0; i < 5; ++i) {
            srv.publish_emotion(happy);
        }

        struct stat st{};
        CHECK(::lstat(existing_dir.c_str(), &st) == 0 && S_ISDIR(st.st_mode));
        for (const std::string& check_dir : {base_dir, existing_dir}) {
            DIR* dp = ::opendir(check_dir.c_str());
            CHECK(dp != nullptr);
            while (dirent* ent = ::readdir(dp)) {
                const std::string name(ent->d_name);
                CHECK(name.rfind(".obs_smartcam_svg_", 0) != 0);
            }
            ::closedir(dp);
        }

        srv.stop();
        std::filesystem::remove_all(base_dir, ec);
    }
}

void test_host_csrf_graceful_teardown_and_resync() {
    ObsServer srv;
    ServerConfig scfg;
    scfg.emotion_enabled = true;
    scfg.camera_enabled = true;
    scfg.auto_frame_enabled = true;
    scfg.reactions_enabled = true;
    const int port = start_test_server(srv, scfg, 19350);

    // Missing Host on HTTP/1.1 -> 400; missing Host on HTTP/1.0 -> 200
    CHECK(raw_http_request(port, "GET /health HTTP/1.1\r\nConnection: close\r\n\r\n")
              .find("400 Bad Request") != std::string::npos);
    CHECK(raw_http_request(port, "GET /health HTTP/1.0\r\n\r\n")
              .find("200 OK") != std::string::npos);

    // Duplicate Host -> 400 (HTTP/1.1 and HTTP/1.0)
    CHECK(raw_http_request(port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nHost: localhost\r\n\r\n")
              .find("400 Bad Request") != std::string::npos);
    CHECK(raw_http_request(port, "GET /health HTTP/1.0\r\nHost: 127.0.0.1\r\nHost: 127.0.0.1\r\n\r\n")
              .find("400 Bad Request") != std::string::npos);

    // DNS-rebinding Host mismatch / wrong port -> 403 Forbidden with zero side effects
    CHECK(raw_http_request(port, "GET /health HTTP/1.1\r\nHost: evil.example\r\n\r\n")
              .find("403 Forbidden") != std::string::npos);
    CHECK(raw_http_request(port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1:9999\r\n\r\n")
              .find("403 Forbidden") != std::string::npos);
    CHECK(raw_http_request(port, "POST /api/calibrate HTTP/1.1\r\nHost: evil.example\r\n\r\n")
              .find("403 Forbidden") != std::string::npos);
    CHECK(!srv.take_calibrate_request());

    // Matching Host:port -> 200 OK
    CHECK(raw_http_request(port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1:" + std::to_string(port) + "\r\n\r\n")
              .find("200 OK") != std::string::npos);

    // Cross-origin CSRF protection on all 4 POST /api/* endpoints
    const char* post_endpoints[] = {
        "/api/calibrate",
        "/api/calibrate/reset",
        "/api/framing/reset",
        "/api/reactions/trigger?name=hearts",
    };
    const char* forbidden_headers[] = {
        "Origin: http://evil.example\r\n",
        "Sec-Fetch-Site: Cross-Site\r\n",
        "Sec-Fetch-Site: same-origin, cross-site\r\n",
        "Sec-Fetch-Site: unknown-site\r\n",
        "Sec-Fetch-Site: same-origin\r\nSec-Fetch-Site: same-site\r\n",
        "Sec-Fetch-Site: \r\n",
        "Origin: http://localhost:8787\r\nOrigin: http://localhost:8787\r\n",
        "Origin: null\r\n",
    };
    for (const char* ep : post_endpoints) {
        for (const char* hdr : forbidden_headers) {
            const std::string r = http_request(port, "POST", ep, hdr);
            CHECK(r.find("403 Forbidden") != std::string::npos);
            CHECK(r.find(R"({"ok":false,"error":"cross_origin_forbidden"})") != std::string::npos);
        }
    }
    CHECK(!srv.take_calibrate_request());
    CHECK(!srv.take_calibrate_reset_request());
    CHECK(!srv.take_framing_reset_request());
    CHECK(srv.take_manual_reaction_request() == ReactionKind::None);

    // Positive Fetch Metadata allowlist checks (same-site and none)
    CHECK(http_request(port, "POST", "/api/calibrate", "Sec-Fetch-Site: same-site\r\n")
              .find("200 OK") != std::string::npos);
    CHECK(srv.take_calibrate_request());
    CHECK(http_request(port, "POST", "/api/calibrate", "Sec-Fetch-Site: none\r\n")
              .find("200 OK") != std::string::npos);
    CHECK(srv.take_calibrate_request());

    // Cross-site resource-slot protection on /video, /stream, /camera.mjpg, /snapshot.jpg, and all SSE routes
    for (const char* vpath : {"/video", "/stream", "/camera.mjpg"}) {
        for (const char* hdr : forbidden_headers) {
            const std::string r = http_request(port, "GET", vpath, hdr);
            CHECK(r.find("403 Forbidden") != std::string::npos);
            CHECK(r.find(R"({"ok":false,"error":"cross_origin_forbidden"})") != std::string::npos);
        }
    }
    CHECK(srv.video_client_count() == 0);
    CHECK(!srv.wants_video_frame());

    {
        const auto t0 = std::chrono::steady_clock::now();
        const std::string r_snap_origin = http_request(port, "GET", "/snapshot.jpg", "Origin: http://evil.example\r\n");
        const std::string r_snap_sfs = http_request(port, "GET", "/snapshot.jpg", "Sec-Fetch-Site: CROSS-SITE\r\n");
        const auto dt_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                               std::chrono::steady_clock::now() - t0)
                               .count();
        CHECK(r_snap_origin.find("403 Forbidden") != std::string::npos);
        CHECK(r_snap_origin.find(R"({"ok":false,"error":"cross_origin_forbidden"})") != std::string::npos);
        CHECK(r_snap_sfs.find("403 Forbidden") != std::string::npos);
        CHECK(dt_ms < 250);
        CHECK(!srv.wants_video_frame());
    }

    for (const char* sse_path : {"/api/emotion/events", "/events", "/api/framing/events", "/api/reactions/events"}) {
        for (const char* hdr : forbidden_headers) {
            const std::string r = http_request(port, "GET", sse_path, hdr);
            CHECK(r.find("403 Forbidden") != std::string::npos);
            CHECK(r.find("Cross-Origin-Resource-Policy: same-site\r\n") != std::string::npos);
            CHECK(r.find(R"({"ok":false,"error":"cross_origin_forbidden"})") != std::string::npos);
        }
    }
    CHECK(srv.sse_client_count() == 0);

    // Cross-origin read hardening on state endpoints (GET + bodyless HEAD -> 403 + CORP)
    for (const char* state_path : {"/api/framing/state", "/api/reactions/state",
                                   "/api/emotion/state", "/api/state"}) {
        for (const char* hdr : forbidden_headers) {
            const std::string r = http_request(port, "GET", state_path, hdr);
            CHECK(r.find("403 Forbidden") != std::string::npos);
            CHECK(r.find("Cross-Origin-Resource-Policy: same-site\r\n") != std::string::npos);
            CHECK(r.find(R"({"ok":false,"error":"cross_origin_forbidden"})") != std::string::npos);
        }
        const std::string rh = http_request(port, "HEAD", state_path, "Origin: http://evil.example\r\n");
        CHECK(rh.find("403 Forbidden") != std::string::npos);
        CHECK(rh.find("Cross-Origin-Resource-Policy: same-site\r\n") != std::string::npos);
        const size_t rh_sep = rh.find("\r\n\r\n");
        CHECK(rh_sep != std::string::npos && rh_sep + 4 == rh.size());
    }
    for (const char* open_path : {"/health", "/api/status"}) {
        const std::string r1 = http_request(port, "GET", open_path, "Origin: http://evil.example\r\n");
        CHECK(r1.find("200 OK") != std::string::npos);
        CHECK(r1.find("Access-Control-Allow-Origin:") == std::string::npos);
        const std::string r2 = http_request(port, "GET", open_path, "Sec-Fetch-Site: cross-site\r\n");
        CHECK(r2.find("200 OK") != std::string::npos);
    }

    // Graceful HTTP teardown (RFC 9112 §9.6): POST with unread >4 KiB (8192B) body receives clean 200 OK without ECONNRESET
    {
        std::string body(8192, 'x');
        std::string req = "POST /api/calibrate HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 8192\r\n"
                          "Connection: close\r\n\r\n" +
                          body;
        int recv_err = -1;
        const std::string resp = raw_http_request(port, req, false, &recv_err);
        CHECK(recv_err == 0);
        CHECK(resp.find("200 OK") != std::string::npos);
        CHECK(resp.find("\"action\":\"calibrate\"") != std::string::npos);
        CHECK(srv.take_calibrate_request());
    }

    // SSE dirty resync after transient backpressure (recovers latest state without a new publish)
    {
        int sfd = connect_local(port);
        CHECK(sfd >= 0);
        int small_rcv = 4096;
        ::setsockopt(sfd, SOL_SOCKET, SO_RCVBUF, &small_rcv, sizeof(small_rcv));
        const std::string sreq = "GET /api/emotion/events HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
        CHECK(::send(sfd, sreq.data(), sreq.size(), MSG_NOSIGNAL) == static_cast<ssize_t>(sreq.size()));
        for (int i = 0; i < 40 && srv.sse_client_count() == 0; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        CHECK(srv.sse_client_count() == 1);

        EmotionState fill{};
        fill.enabled = true;
        fill.visible = true;
        fill.emotion = std::string(1024, 'R');
        int prev_avail = -1;
        int plateau = 0;
        for (int i = 0; i < 2000 && plateau < 3; ++i) {
            fill.confidence = 0.1f + 0.0001f * static_cast<float>(i % 500);
            srv.publish_emotion(fill);
            int avail = 0;
            ::ioctl(sfd, FIONREAD, &avail);
            if (avail > 0 && avail == prev_avail) {
                ++plateau;
            } else {
                plateau = 0;
                prev_avail = avail;
            }
        }
        CHECK(srv.sse_client_count() == 1);

        EmotionState final_st{};
        final_st.enabled = true;
        final_st.visible = true;
        final_st.emotion = "FINAL_RESYNC_STATE";
        final_st.confidence = 0.99f;
        srv.publish_emotion(final_st);
        CHECK(srv.sse_client_count() == 1);

        timeval tv{0, 100000};
        ::setsockopt(sfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        std::string received;
        char buf[8192];
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(900);
        while (std::chrono::steady_clock::now() < deadline &&
               received.find("FINAL_RESYNC_STATE") == std::string::npos) {
            const ssize_t n = ::recv(sfd, buf, sizeof(buf), 0);
            if (n > 0) {
                received.append(buf, static_cast<size_t>(n));
            }
        }
        CHECK(received.find("FINAL_RESYNC_STATE") != std::string::npos);
        ::close(sfd);
    }

    // Cancellable shutdown with stalled MJPEG client & waiting /snapshot.jpg caller
    {
        int stalled_mjpeg = connect_local(port);
        CHECK(stalled_mjpeg >= 0);
        int small_rcv = 4096;
        ::setsockopt(stalled_mjpeg, SOL_SOCKET, SO_RCVBUF, &small_rcv, sizeof(small_rcv));
        const std::string vreq = "GET /video HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
        CHECK(::send(stalled_mjpeg, vreq.data(), vreq.size(), MSG_NOSIGNAL) == static_cast<ssize_t>(vreq.size()));
        for (int i = 0; i < 40 && srv.video_client_count() == 0; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        CHECK(srv.video_client_count() == 1);

        std::vector<uint8_t> big_jpg(64 * 1024, 0xAB);
        for (int i = 0; i < 32; ++i) {
            srv.publish_video(big_jpg);
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }

        std::thread snap_waiter([&]() {
            (void)http_request(port, "GET", "/snapshot.jpg");
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(20));

        const auto s0 = std::chrono::steady_clock::now();
        srv.stop();
        const auto stop_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                 std::chrono::steady_clock::now() - s0)
                                 .count();
        CHECK(stop_ms < 500);
        snap_waiter.join();
        ::close(stalled_mjpeg);
    }
}

void test_wildcard_lan_and_disabled_feature_conflicts() {
    // Live server bound to 0.0.0.0 accepts LAN Host headers & matching Origin, rejects mismatched Origin / bad Host
    ObsServer lan_srv;
    ServerConfig lan_cfg;
    lan_cfg.host = "0.0.0.0";
    lan_cfg.emotion_enabled = true;
    lan_cfg.camera_enabled = true;
    lan_cfg.reactions_enabled = true;
    const int lan_port = start_test_server(lan_srv, lan_cfg, 19410);

    const std::string lan_host = "192.168.1.50:" + std::to_string(lan_port);
    CHECK(raw_http_request(lan_port, "GET /health HTTP/1.1\r\nHost: " + lan_host + "\r\nConnection: close\r\n\r\n")
              .find("200 OK") != std::string::npos);
    CHECK(raw_http_request(lan_port, "GET /health HTTP/1.1\r\nHost: obs.lan:" + std::to_string(lan_port) +
                                         "\r\nConnection: close\r\n\r\n")
              .find("200 OK") != std::string::npos);
    CHECK(raw_http_request(lan_port, "GET /health HTTP/1.1\r\nHost: bad/host\r\nConnection: close\r\n\r\n")
              .find("403 Forbidden") != std::string::npos);

    const std::string lan_post_ok = raw_http_request(
        lan_port, "POST /api/calibrate HTTP/1.1\r\nHost: " + lan_host + "\r\nOrigin: http://" + lan_host +
                      "\r\nConnection: close\r\n\r\n");
    CHECK(lan_post_ok.find("200 OK") != std::string::npos);
    CHECK(lan_srv.take_calibrate_request());

    const std::string lan_post_bad = raw_http_request(
        lan_port, "POST /api/calibrate HTTP/1.1\r\nHost: " + lan_host +
                      "\r\nOrigin: http://evil.example:" + std::to_string(lan_port) +
                      "\r\nConnection: close\r\n\r\n");
    CHECK(lan_post_bad.find("403 Forbidden") != std::string::npos);
    CHECK(!lan_srv.take_calibrate_request());
    lan_srv.stop();

    // 409 Conflict for disabled reactions, disabled emotion, and disabled camera
    ObsServer dis_srv;
    ServerConfig dis_cfg;
    dis_cfg.emotion_enabled = false;
    dis_cfg.camera_enabled = false;
    dis_cfg.auto_frame_enabled = false;
    dis_cfg.reactions_enabled = false;
    const int dis_port = start_test_server(dis_srv, dis_cfg, 19460);

    const std::string r_react = http_request(dis_port, "POST", "/api/reactions/trigger?name=hearts");
    CHECK(r_react.find("409 Conflict") != std::string::npos);
    CHECK(r_react.find("\"reactions_disabled\"") != std::string::npos);
    CHECK(dis_srv.take_manual_reaction_request() == ReactionKind::None);

    const std::string r_cal = http_request(dis_port, "POST", "/api/calibrate");
    CHECK(r_cal.find("409 Conflict") != std::string::npos);
    CHECK(r_cal.find("\"emotion_disabled\"") != std::string::npos);
    CHECK(!dis_srv.take_calibrate_request());

    const std::string r_cal_rst = http_request(dis_port, "POST", "/api/calibrate/reset");
    CHECK(r_cal_rst.find("409 Conflict") != std::string::npos);
    CHECK(r_cal_rst.find("\"emotion_disabled\"") != std::string::npos);
    CHECK(!dis_srv.take_calibrate_reset_request());

    const std::string r_frm_rst = http_request(dis_port, "POST", "/api/framing/reset");
    CHECK(r_frm_rst.find("409 Conflict") != std::string::npos);
    CHECK(r_frm_rst.find("\"camera_disabled\"") != std::string::npos);
    CHECK(!dis_srv.take_framing_reset_request());

    CHECK(http_request(dis_port, "GET", "/video").find("503 Service Unavailable") != std::string::npos);
    CHECK(http_request(dis_port, "GET", "/snapshot.jpg").find("503 Service Unavailable") != std::string::npos);
    CHECK(http_request(dis_port, "HEAD", "/snapshot.jpg").find("503 Service Unavailable") != std::string::npos);
    dis_srv.stop();
}

void test_snapshot_concurrency_sse_delta_and_route_edge_cases() {
    // Concurrent /snapshot.jpg waiters sharing ONE publish_video() wakeup + post-stop publish rejection
    {
        ObsServer srv;
        ServerConfig scfg;
        scfg.camera_enabled = true;
        const int port = start_test_server(srv, scfg, 19510);

        const std::vector<uint8_t> shared_jpg = {0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 0x42, 0x43, 0xFF, 0xD9};
        const std::string expected_body(reinterpret_cast<const char*>(shared_jpg.data()), shared_jpg.size());

        std::string resps[3];
        std::thread waiters[3];
        for (int i = 0; i < 3; ++i) {
            waiters[i] = std::thread([&, i]() {
                resps[i] = http_request(port, "GET", "/snapshot.jpg");
            });
        }
        for (int i = 0; i < 50 && !srv.wants_video_frame(); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        CHECK(srv.wants_video_frame());
        std::this_thread::sleep_for(std::chrono::milliseconds(60));
        srv.publish_video(shared_jpg);

        for (auto& t : waiters) t.join();
        for (int i = 0; i < 3; ++i) {
            CHECK(resps[i].find("200 OK") != std::string::npos);
            CHECK(resps[i].find("Content-Type: image/jpeg\r\n") != std::string::npos);
            const size_t sep = resps[i].find("\r\n\r\n");
            CHECK(sep != std::string::npos && resps[i].substr(sep + 4) == expected_body);
        }
        CHECK(!srv.wants_video_frame());

        CHECK(http_request(port, "GET", "/snapshot.jpg").find("503 Service Unavailable") != std::string::npos);

        srv.stop();
        srv.publish_video(shared_jpg);
        const int port2 = start_test_server(srv, scfg, 19530);
        CHECK(http_request(port2, "GET", "/snapshot.jpg").find("503 Service Unavailable") != std::string::npos);
        srv.stop();
    }

    // SSE attach delta delivery + legacy /events live broadcast +
    // already-disconnected incoming peer not evicting healthy client at 32-client cap
    {
        ObsServer srv;
        ServerConfig scfg;
        const int port = start_test_server(srv, scfg, 19560);

        auto open_sse = [&](const std::string& path) -> int {
            int fd = connect_local(port);
            CHECK(fd >= 0);
            const std::string r = "GET " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
            CHECK(::send(fd, r.data(), r.size(), MSG_NOSIGNAL) == static_cast<ssize_t>(r.size()));
            return fd;
        };

        // Legacy /events live broadcast
        {
            int leg_fd = open_sse("/events");
            const std::string init = recv_until_double_lf(leg_fd);
            CHECK(init.find("200 OK") != std::string::npos);
            CHECK(init.find("text/event-stream") != std::string::npos);
            CHECK(init.find("Cross-Origin-Resource-Policy: same-site\r\n") != std::string::npos);
            CHECK(init.find("data: {") != std::string::npos);

            EmotionState emo{};
            emo.enabled = true;
            emo.visible = true;
            emo.emotion = "LEGACY_EVENTS_OK";
            emo.confidence = 0.88f;
            srv.publish_emotion(emo);

            const std::string live = recv_until_double_lf(leg_fd);
            CHECK(live.find("\"emotion\":\"LEGACY_EVENTS_OK\"") != std::string::npos);
            ::close(leg_fd);
            for (int i = 0; i < 40 && srv.sse_client_count() > 0; ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            }
            CHECK(srv.sse_client_count() == 0);
        }

        // SSE attach delta delivery while initial snapshot send is paused
        {
            EmotionState huge_init{};
            huge_init.enabled = true;
            huge_init.visible = true;
            huge_init.emotion = std::string(6 * 1024 * 1024, 'A');
            huge_init.confidence = 0.50f;
            srv.publish_emotion(huge_init);

            int dfd = ::socket(AF_INET, SOCK_STREAM, 0);
            CHECK(dfd >= 0);
            int tiny_rcv = 4096;
            ::setsockopt(dfd, SOL_SOCKET, SO_RCVBUF, &tiny_rcv, sizeof(tiny_rcv));
            timeval tv_init{2, 0};
            ::setsockopt(dfd, SOL_SOCKET, SO_RCVTIMEO, &tv_init, sizeof(tv_init));
            ::setsockopt(dfd, SOL_SOCKET, SO_SNDTIMEO, &tv_init, sizeof(tv_init));
            sockaddr_in daddr{};
            daddr.sin_family = AF_INET;
            daddr.sin_port = htons(static_cast<uint16_t>(port));
            ::inet_pton(AF_INET, "127.0.0.1", &daddr.sin_addr);
            CHECK(::connect(dfd, reinterpret_cast<sockaddr*>(&daddr), sizeof(daddr)) == 0);

            const std::string req = "GET /api/emotion/events HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
            CHECK(::send(dfd, req.data(), req.size(), MSG_NOSIGNAL) == static_cast<ssize_t>(req.size()));

            int avail = 0;
            for (int i = 0; i < 100 && avail == 0; ++i) {
                ::ioctl(dfd, FIONREAD, &avail);
                if (avail == 0) std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            CHECK(avail > 0);
            CHECK(srv.sse_client_count() == 0);

            EmotionState delta_st{};
            delta_st.enabled = true;
            delta_st.visible = true;
            delta_st.emotion = "ATTACH_DELTA_OK";
            delta_st.confidence = 0.97f;
            srv.publish_emotion(delta_st);

            int big_rcv = 2 * 1024 * 1024;
            ::setsockopt(dfd, SOL_SOCKET, SO_RCVBUF, &big_rcv, sizeof(big_rcv));
            timeval tv{0, 200000};
            ::setsockopt(dfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
            std::string window;
            std::vector<char> buf(65536);
            bool saw_init = false;
            bool found_delta = false;
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(2500);
            while (std::chrono::steady_clock::now() < deadline && !found_delta) {
                int qa = 1;
                ::setsockopt(dfd, IPPROTO_TCP, TCP_QUICKACK, &qa, sizeof(qa));
                const ssize_t n = ::recv(dfd, buf.data(), buf.size(), 0);
                if (n > 0) {
                    window.append(buf.data(), static_cast<size_t>(n));
                    if (!saw_init && window.find("AAAAAAAAAAAAAAAA") != std::string::npos) {
                        saw_init = true;
                    }
                    if (window.find("\"emotion\":\"ATTACH_DELTA_OK\"") != std::string::npos) {
                        found_delta = true;
                    }
                    if (window.size() > 128) {
                        window.erase(0, window.size() - 128);
                    }
                } else if (n == 0) {
                    break;
                }
            }
            CHECK(saw_init);
            CHECK(found_delta);
            ::close(dfd);
            for (int i = 0; i < 40 && srv.sse_client_count() > 0; ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            }
            CHECK(srv.sse_client_count() == 0);
        }

        // Already-disconnected incoming peer must NOT evict healthy oldest client at 32-client cap
        {
            std::vector<int> healthy;
            healthy.reserve(32);
            for (int i = 0; i < 32; ++i) {
                int fd = open_sse("/api/framing/events");
                CHECK(recv_until_double_lf(fd).find("text/event-stream") != std::string::npos);
                healthy.push_back(fd);
            }
            for (int i = 0; i < 40 && srv.sse_client_count() < 32; ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
            CHECK(srv.sse_client_count() == 32);

            int dead_in = connect_local(port);
            CHECK(dead_in >= 0);
            const std::string req = "GET /api/framing/events HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
            // MSG_MORE holds the request back so it arrives together with the hang-up below.
            CHECK(::send(dead_in, req.data(), req.size(), MSG_NOSIGNAL | MSG_MORE) == static_cast<ssize_t>(req.size()));
            CHECK(::shutdown(dead_in, SHUT_WR) == 0);

            char drain[1024];
            while (::recv(dead_in, drain, sizeof(drain), 0) > 0) {
            }
            ::close(dead_in);

            CHECK(srv.sse_client_count() == 32);
            FramingState f_check{};
            f_check.zoom = 1.88f;
            srv.publish_framing(f_check);
            CHECK(recv_until_double_lf(healthy[0]).find("\"zoom\":1.8800") != std::string::npos);
            CHECK(recv_until_double_lf(healthy[31]).find("\"zoom\":1.8800") != std::string::npos);

            for (int fd : healthy) ::close(fd);
        }

        srv.stop();
    }

    // HTTP accept-queue saturation (>40 simultaneous idle sockets) -> clean FD closure & /health recovery
    {
        ObsServer srv;
        ServerConfig scfg;
        const int port = start_test_server(srv, scfg, 19610);

        constexpr int kTotalIdle = 48; // exceeds 8 workers + 32 queue = 40
        std::vector<int> idle_fds;
        idle_fds.reserve(kTotalIdle);
        for (int i = 0; i < kTotalIdle; ++i) {
            int fd = connect_local(port, 1);
            if (fd >= 0) {
                idle_fds.push_back(fd);
            }
        }
        CHECK(idle_fds.size() >= 44);

        int closed_overflow = 0;
        const auto poll_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
        while (std::chrono::steady_clock::now() < poll_deadline && closed_overflow == 0) {
            for (int fd : idle_fds) {
                pollfd pfd{fd, POLLIN | POLLHUP | POLLERR, 0};
                if (::poll(&pfd, 1, 0) > 0) {
                    char b = 0;
                    const ssize_t n = ::recv(fd, &b, 1, MSG_PEEK | MSG_DONTWAIT);
                    if (n == 0 || (pfd.revents & (POLLHUP | POLLERR))) {
                        ++closed_overflow;
                    }
                }
            }
            if (closed_overflow == 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
        }
        CHECK(closed_overflow >= 1);

        for (int fd : idle_fds) ::close(fd);
        idle_fds.clear();

        const auto t0 = std::chrono::steady_clock::now();
        const std::string health = http_request(port, "GET", "/health");
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - t0)
                            .count();
        CHECK(health.find("200 OK") != std::string::npos);
        CHECK(ms < 500);
        srv.stop();
    }

    // Live OPTIONS *, /emoji traversal & query stripping, /api/reactions/trigger query edge cases,
    // and positive same-origin/same-site/none checks on state endpoints
    {
        ObsServer srv;
        ServerConfig scfg;
        scfg.emotion_enabled = true;
        scfg.camera_enabled = true;
        scfg.reactions_enabled = true;
        const int port = start_test_server(srv, scfg, 19660);

        const std::string opt_star = raw_http_request(
            port, "OPTIONS * HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: http://127.0.0.1:8787\r\nConnection: close\r\n\r\n");
        CHECK(opt_star.find("204 No Content") != std::string::npos);
        CHECK(opt_star.find("Allow: GET, POST, OPTIONS\r\n") != std::string::npos);
        CHECK(opt_star.find("Access-Control-Allow-Origin: http://127.0.0.1:8787\r\n") != std::string::npos);

        const std::string trav = http_request(port, "GET", "/emoji/../../../etc/passwd.svg");
        CHECK(trav.find("200 OK") != std::string::npos);
        CHECK(trav.find("Content-Type: image/svg+xml") != std::string::npos);
        CHECK(trav.find("Content-Security-Policy: default-src 'none'; style-src 'unsafe-inline'; "
                        "base-uri 'none'; form-action 'none'; frame-ancestors 'self'\r\n") !=
              std::string::npos);
        CHECK(trav.find("X-Frame-Options: SAMEORIGIN\r\n") != std::string::npos);
        CHECK(trav.find("Referrer-Policy: no-referrer\r\n") != std::string::npos);
        CHECK(trav.find("Cross-Origin-Resource-Policy:") == std::string::npos);
        CHECK(trav.find("root:") == std::string::npos);
        CHECK(trav.find("/bin/") == std::string::npos);
        const size_t trav_sep = trav.find("\r\n\r\n");
        CHECK(trav_sep != std::string::npos);
        CHECK(trav.substr(trav_sep + 4) ==
              R"(<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"></svg>)");

        const std::string hap_plain = http_request(port, "GET", "/emoji/Happiness.svg");
        const std::string hap_query = http_request(port, "GET", "/emoji/Happiness.svg?v=1");
        const size_t p_sep = hap_plain.find("\r\n\r\n");
        const size_t q_sep = hap_query.find("\r\n\r\n");
        CHECK(hap_query.find("200 OK") != std::string::npos);
        CHECK(p_sep != std::string::npos && q_sep != std::string::npos);
        CHECK(hap_query.substr(q_sep + 4) == hap_plain.substr(p_sep + 4));
        CHECK(hap_query.find("blink") != std::string::npos);

        CHECK(http_request(port, "POST", "/api/reactions/trigger")
                  .find("400 Bad Request") != std::string::npos);
        CHECK(srv.take_manual_reaction_request() == ReactionKind::None);

        CHECK(http_request(port, "POST", "/api/reactions/trigger?name=")
                  .find("400 Bad Request") != std::string::npos);
        CHECK(srv.take_manual_reaction_request() == ReactionKind::None);

        CHECK(http_request(port, "POST", "/api/reactions/trigger?name=&name=hearts")
                  .find("400 Bad Request") != std::string::npos);
        CHECK(srv.take_manual_reaction_request() == ReactionKind::None);

        const std::string dup_ok = http_request(port, "POST", "/api/reactions/trigger?name=lasers&name=hearts");
        CHECK(dup_ok.find("200 OK") != std::string::npos);
        CHECK(dup_ok.find("\"reaction\":\"lasers\"") != std::string::npos);
        CHECK(srv.take_manual_reaction_request() == ReactionKind::Lasers);

        const std::string mixed_ok = http_request(port, "POST", "/api/reactions/trigger?name=FiReWoRkS");
        CHECK(mixed_ok.find("200 OK") != std::string::npos);
        CHECK(mixed_ok.find("\"reaction\":\"fireworks\"") != std::string::npos);
        CHECK(srv.take_manual_reaction_request() == ReactionKind::Fireworks);

        for (const char* sp : {"/api/framing/state", "/api/reactions/state",
                               "/api/emotion/state", "/api/state"}) {
            for (const char* ok_hdr : {"Origin: http://localhost:8787\r\nSec-Fetch-Site: same-origin\r\n",
                                       "Sec-Fetch-Site: same-site\r\n",
                                       "Sec-Fetch-Site: none\r\n"}) {
                const std::string r = http_request(port, "GET", sp, ok_hdr);
                CHECK(r.find("200 OK") != std::string::npos);
                CHECK(r.find("Cross-Origin-Resource-Policy: same-site\r\n") != std::string::npos);
            }
        }

        srv.stop();
    }
}

void test_snapshot_freshness_bind_atomicity_and_cors_corp() {
    // /snapshot.jpg unconditional 500ms freshness window even with active MJPEG client
    {
        ObsServer srv;
        ServerConfig scfg;
        scfg.camera_enabled = true;
        const int port = start_test_server(srv, scfg, 19710);

        int vfd = connect_local(port);
        CHECK(vfd >= 0);
        const std::string vreq = "GET /video HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
        CHECK(::send(vfd, vreq.data(), vreq.size(), MSG_NOSIGNAL) == static_cast<ssize_t>(vreq.size()));
        for (int i = 0; i < 40 && srv.video_client_count() == 0; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        CHECK(srv.video_client_count() == 1);

        const std::vector<uint8_t> frame1 = {0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 0x11, 0xFF, 0xD9};
        srv.publish_video(frame1);

        const std::string fresh = http_request(port, "GET", "/snapshot.jpg");
        CHECK(fresh.find("200 OK") != std::string::npos);

        std::this_thread::sleep_for(std::chrono::milliseconds(600));
        CHECK(srv.video_client_count() == 1);
        const std::string stalled = http_request(port, "GET", "/snapshot.jpg");
        CHECK(stalled.find("503 Service Unavailable") != std::string::npos);

        const std::vector<uint8_t> frame2 = {0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 0x22, 0xFF, 0xD9};
        const std::string frame2_body(reinterpret_cast<const char*>(frame2.data()), frame2.size());
        std::string snap_a;
        std::string snap_b;
        std::thread ta([&]() { snap_a = http_request(port, "GET", "/snapshot.jpg"); });
        std::thread tb([&]() { snap_b = http_request(port, "GET", "/snapshot.jpg"); });
        std::this_thread::sleep_for(std::chrono::milliseconds(60));
        srv.publish_video(frame2);
        ta.join();
        tb.join();
        CHECK(snap_a.find("200 OK") != std::string::npos && snap_a.find(frame2_body) != std::string::npos);
        CHECK(snap_b.find("200 OK") != std::string::npos && snap_b.find(frame2_body) != std::string::npos);

        srv.stop();
        ::close(vfd);
    }

    // ObsServer::start() bind atomicity & publish_emotion() running_ guard
    {
        char dir_tmpl[] = "/tmp/obs_smartcam_bind_atom_XXXXXX";
        char* dir_cstr = ::mkdtemp(dir_tmpl);
        CHECK(dir_cstr != nullptr);
        const std::string base_dir(dir_cstr);
        const std::string failed_svg = base_dir + "/should_not_exist.svg";
        const std::string live_svg = base_dir + "/live.svg";
        std::error_code ec;

        ObsServer blocker;
        ServerConfig bcfg;
        const int busy_port = start_test_server(blocker, bcfg, 19750);

        ObsServer srv;
        const std::string orig_url = srv.base_url();
        std::string err;

        ServerConfig bad_port{};
        bad_port.port = 0;
        bad_port.out_svg_path = failed_svg;
        CHECK(!srv.start(bad_port, err) && !err.empty());
        CHECK(srv.base_url() == orig_url);
        CHECK(!std::filesystem::exists(failed_svg));

        ServerConfig bad_ip{};
        bad_ip.host = "999.999.999.999";
        bad_ip.port = 19760;
        bad_ip.out_svg_path = failed_svg;
        CHECK(!srv.start(bad_ip, err) && !err.empty());
        CHECK(srv.base_url() == orig_url);
        CHECK(!std::filesystem::exists(failed_svg));

        ServerConfig busy_cfg{};
        busy_cfg.host = "127.0.0.1";
        busy_cfg.port = busy_port;
        busy_cfg.out_svg_path = failed_svg;
        CHECK(!srv.start(busy_cfg, err) && !err.empty());
        CHECK(srv.base_url() == orig_url);
        CHECK(!std::filesystem::exists(failed_svg));

        EmotionState happy{};
        happy.enabled = true;
        happy.visible = true;
        happy.emotion = "Happiness";
        srv.publish_emotion(happy);
        CHECK(!std::filesystem::exists(failed_svg));

        ServerConfig live_cfg{};
        live_cfg.emotion_enabled = true;
        live_cfg.out_svg_path = live_svg;
        const int live_port = start_test_server(srv, live_cfg, 19770);
        CHECK(std::filesystem::exists(live_svg));
        CHECK(!srv.start(bad_port, err));
        CHECK(http_request(live_port, "GET", "/health").find("200 OK") != std::string::npos);

        srv.stop();
        CHECK(::unlink(live_svg.c_str()) == 0);
        EmotionState surprise{};
        surprise.enabled = true;
        surprise.visible = true;
        surprise.emotion = "Surprise";
        srv.publish_emotion(surprise);
        CHECK(!std::filesystem::exists(live_svg));

        blocker.stop();
        std::filesystem::remove_all(base_dir, ec);
    }

    // CORS reflection omission on 400/403/cross-site OPTIONS, CORP on all POST API responses,
    // non-OPTIONS asterisk-form 400, and case-insensitive RFC 3986 loopback Origin
    {
        ObsServer srv;
        ServerConfig scfg;
        scfg.emotion_enabled = true;
        scfg.camera_enabled = true;
        scfg.reactions_enabled = true;
        const int port = start_test_server(srv, scfg, 19810);

        const std::string spoof_hdr = "Origin: http://localhost:8787\r\nSec-Fetch-Site: cross-site\r\n";
        for (const char* get_path : {"/video", "/snapshot.jpg", "/api/emotion/events", "/api/emotion/state"}) {
            const std::string r = http_request(port, "GET", get_path, spoof_hdr);
            CHECK(r.find("403 Forbidden") != std::string::npos);
            CHECK(r.find("Access-Control-Allow-Origin:") == std::string::npos);
            CHECK(r.find("Cross-Origin-Resource-Policy: same-site\r\n") != std::string::npos);
        }
        for (const char* post_path : {"/api/calibrate", "/api/calibrate/reset",
                                      "/api/framing/reset", "/api/reactions/trigger?name=hearts"}) {
            const std::string r = http_request(port, "POST", post_path, spoof_hdr);
            CHECK(r.find("403 Forbidden") != std::string::npos);
            CHECK(r.find("Access-Control-Allow-Origin:") == std::string::npos);
            CHECK(r.find("Cross-Origin-Resource-Policy: same-site\r\n") != std::string::npos);
        }

        const std::string h400_missing = raw_http_request(
            port, "GET /health HTTP/1.1\r\nOrigin: http://localhost:8787\r\nConnection: close\r\n\r\n");
        CHECK(h400_missing.find("400 Bad Request") != std::string::npos);
        CHECK(h400_missing.find("Access-Control-Allow-Origin:") == std::string::npos);

        const std::string h400_dup = raw_http_request(
            port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nHost: localhost\r\n"
                  "Origin: http://localhost:8787\r\nConnection: close\r\n\r\n");
        CHECK(h400_dup.find("400 Bad Request") != std::string::npos);
        CHECK(h400_dup.find("Access-Control-Allow-Origin:") == std::string::npos);

        const std::string h403_evil = raw_http_request(
            port, "GET /health HTTP/1.1\r\nHost: evil.example\r\n"
                  "Origin: http://localhost:8787\r\nConnection: close\r\n\r\n");
        CHECK(h403_evil.find("403 Forbidden") != std::string::npos);
        CHECK(h403_evil.find("Access-Control-Allow-Origin:") == std::string::npos);

        const std::string opt_xsite = http_request(port, "OPTIONS", "/api/calibrate", spoof_hdr);
        CHECK(opt_xsite.find("204 No Content") != std::string::npos);
        CHECK(opt_xsite.find("Access-Control-Allow-Origin:") == std::string::npos);

        const std::string opt_ok = http_request(
            port, "OPTIONS", "/api/calibrate",
            "Origin: http://127.0.0.1:8787\r\nSec-Fetch-Site: same-origin\r\n");
        CHECK(opt_ok.find("204 No Content") != std::string::npos);
        CHECK(opt_ok.find("Access-Control-Allow-Origin: http://127.0.0.1:8787\r\n") != std::string::npos);

        for (const char* post_path : {"/api/calibrate", "/api/calibrate/reset",
                                      "/api/framing/reset", "/api/reactions/trigger?name=hearts"}) {
            const std::string r200 = http_request(port, "POST", post_path);
            CHECK(r200.find("200 OK") != std::string::npos);
            CHECK(r200.find("Cross-Origin-Resource-Policy: same-site\r\n") != std::string::npos);

            const std::string r405 = http_request(port, "GET", post_path);
            CHECK(r405.find("405 Method Not Allowed") != std::string::npos);
            CHECK(r405.find("Cross-Origin-Resource-Policy: same-site\r\n") != std::string::npos);
        }
        const std::string r400_react = http_request(port, "POST", "/api/reactions/trigger?name=nope");
        CHECK(r400_react.find("400 Bad Request") != std::string::npos);
        CHECK(r400_react.find("Cross-Origin-Resource-Policy: same-site\r\n") != std::string::npos);

        CHECK(http_request(port, "GET", "/health").find("Cross-Origin-Resource-Policy:") == std::string::npos);
        CHECK(http_request(port, "GET", "/api/status").find("Cross-Origin-Resource-Policy:") == std::string::npos);

        CHECK(raw_http_request(port, "GET * HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
                  .find("400 Bad Request") != std::string::npos);
        CHECK(raw_http_request(port, "POST * HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
                  .find("400 Bad Request") != std::string::npos);
        CHECK(raw_http_request(port, "OPTIONS * HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
                  .find("204 No Content") != std::string::npos);

        for (const char* upper_orig : {"HTTP://LOCALHOST:8787", "http://LOCALHOST", "HTTP://127.0.0.1"}) {
            const std::string hdr = std::string("Origin: ") + upper_orig + "\r\n";
            const std::string upper_origin = http_request(port, "POST", "/api/calibrate", hdr);
            CHECK(upper_origin.find("200 OK") != std::string::npos);
            CHECK(upper_origin.find(std::string("Access-Control-Allow-Origin: ") + upper_orig + "\r\n") !=
                  std::string::npos);
            CHECK(srv.take_calibrate_request());
        }

        srv.stop();

        ObsServer dis_srv;
        ServerConfig dcfg;
        dcfg.emotion_enabled = false;
        dcfg.camera_enabled = false;
        dcfg.reactions_enabled = false;
        const int dis_port = start_test_server(dis_srv, dcfg, 19840);
        for (const char* post_path : {"/api/calibrate", "/api/calibrate/reset",
                                      "/api/framing/reset", "/api/reactions/trigger?name=hearts"}) {
            const std::string r409 = http_request(dis_port, "POST", post_path);
            CHECK(r409.find("409 Conflict") != std::string::npos);
            CHECK(r409.find("Cross-Origin-Resource-Policy: same-site\r\n") != std::string::npos);
        }
        dis_srv.stop();
    }
}

void test_head_errors_route_aliases_eaddrinuse_and_stress() {
    // Body-less HEAD error responses (400 malformed/missing/dup Host, 403 bad Host, 404, 503 --no-camera)
    {
        ObsServer srv;
        ServerConfig scfg;
        scfg.emotion_enabled = true;
        scfg.camera_enabled = true;
        scfg.reactions_enabled = true;
        const int port = start_test_server(srv, scfg, 19860);

        auto check_bodyless_head = [](const std::string& resp, const char* expected_status) {
            CHECK(resp.find(expected_status) != std::string::npos);
            const size_t sep = resp.find("\r\n\r\n");
            CHECK(sep != std::string::npos && sep + 4 == resp.size());
        };

        check_bodyless_head(
            raw_http_request(port, "HEAD /health HTTP/1.1\r\nHost: 127.0.0.1\r\nBad : header\r\n\r\n"),
            "400 Bad Request");
        check_bodyless_head(
            raw_http_request(port, "HEAD /health HTTP/1.1\r\nConnection: close\r\n\r\n"),
            "400 Bad Request");
        check_bodyless_head(
            raw_http_request(port, "HEAD /health HTTP/1.1\r\nHost: 127.0.0.1\r\nHost: localhost\r\n"
                                   "Connection: close\r\n\r\n"),
            "400 Bad Request");
        check_bodyless_head(
            raw_http_request(port, "HEAD /health HTTP/1.1\r\nHost: evil.example\r\nConnection: close\r\n\r\n"),
            "403 Forbidden");
        check_bodyless_head(
            http_request(port, "HEAD", "/no-such-route"),
            "404 Not Found");
        srv.stop();

        ObsServer nocam_srv;
        ServerConfig ncfg;
        ncfg.camera_enabled = false;
        ncfg.emotion_enabled = true;
        const int nocam_port = start_test_server(nocam_srv, ncfg, 19880);
        check_bodyless_head(http_request(nocam_port, "HEAD", "/snapshot.jpg"), "503 Service Unavailable");
        nocam_srv.stop();
    }

    // Preserved route aliases (/camera, /frame, /cam, /mask, /emotion, /reactions, .html pages, /camera.mjpg, /api/state)
    {
        ObsServer srv;
        ServerConfig scfg;
        scfg.emotion_enabled = true;
        scfg.camera_enabled = true;
        scfg.auto_frame_enabled = true;
        scfg.reactions_enabled = true;
        const int port = start_test_server(srv, scfg, 19900);

        struct HtmlAlias {
            const char* path;
            const char* marker;
            bool forbid_emotion_sse;
        };
        const HtmlAlias aliases[] = {
            {"/", "OBS Face Emotion Overlay", false},
            {"/emotion", "OBS Face Emotion Overlay", false},
            {"/emotion.html", "OBS Face Emotion Overlay", false},
            {"/index.html", "OBS Face Emotion Overlay", false},
            {"/camera", "OBS Auto-Framed Camera", true},
            {"/frame", "OBS Auto-Framed Camera", true},
            {"/cam", "OBS Auto-Framed Camera", true},
            {"/camera.html", "OBS Auto-Framed Camera", true},
            {"/reactions", "OBS Gesture Reactions", false},
            {"/reactions.html", "OBS Gesture Reactions", false},
            {"/mask", "/api/framing/events", false},
            {"/mask.html", "/api/framing/events", false},
        };
        for (const auto& a : aliases) {
            const std::string g = http_request(port, "GET", a.path);
            CHECK(g.find("200 OK") != std::string::npos);
            CHECK(g.find("text/html") != std::string::npos);
            CHECK(g.find(a.marker) != std::string::npos);
            CHECK(g.find("beforeunload") == std::string::npos);
            if (a.forbid_emotion_sse) {
                CHECK(g.find("/api/emotion/events") == std::string::npos);
            }
            const std::string h = http_request(port, "HEAD", a.path);
            CHECK(h.find("200 OK") != std::string::npos);
            const size_t sep = h.find("\r\n\r\n");
            CHECK(sep != std::string::npos && sep + 4 == h.size());
        }

        EmotionState emo{};
        emo.enabled = true;
        emo.visible = true;
        emo.emotion = "Surprise";
        emo.emoji = "😲";
        emo.confidence = 0.94f;
        srv.publish_emotion(emo);
        const std::string live_state = http_request(port, "GET", "/api/state");
        CHECK(live_state.find("200 OK") != std::string::npos);
        CHECK(live_state.find("Cross-Origin-Resource-Policy: same-site\r\n") != std::string::npos);
        CHECK(live_state.find("\"emotion\":\"Surprise\"") != std::string::npos);

        int mfd = connect_local(port);
        CHECK(mfd >= 0);
        const std::string mreq = "GET /camera.mjpg HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
        CHECK(::send(mfd, mreq.data(), mreq.size(), MSG_NOSIGNAL) == static_cast<ssize_t>(mreq.size()));
        for (int i = 0; i < 40 && srv.video_client_count() == 0; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        CHECK(srv.video_client_count() == 1);
        const std::vector<uint8_t> mjpg = {0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 0x55, 0xFF, 0xD9};
        srv.publish_video(mjpg);
        const std::string expected_part =
            "--frame\r\nContent-Type: image/jpeg\r\n\r\n" +
            std::string(reinterpret_cast<const char*>(mjpg.data()), mjpg.size()) + "\r\n--frame\r\nContent-Type: image/jpeg\r\n\r\n";
        std::string mrecv;
        char mbuf[1024];
        for (int i = 0; i < 16 && mrecv.find(expected_part) == std::string::npos; ++i) {
            const ssize_t n = ::recv(mfd, mbuf, sizeof(mbuf), 0);
            if (n <= 0) break;
            mrecv.append(mbuf, static_cast<size_t>(n));
        }
        CHECK(mrecv.find("200 OK") != std::string::npos);
        CHECK(mrecv.find("multipart/x-mixed-replace; boundary=frame") != std::string::npos);
        CHECK(mrecv.find("Cross-Origin-Resource-Policy: same-site\r\n") != std::string::npos);
        CHECK(mrecv.find(expected_part) != std::string::npos);
        ::close(mfd);
        srv.stop();
    }

    // Explicit EADDRINUSE start() failure verifying false return, preserved existing --out-svg file, and clean stop()
    {
        char dir_tmpl[] = "/tmp/obs_smartcam_eaddrinuse_XXXXXX";
        char* dir_cstr = ::mkdtemp(dir_tmpl);
        CHECK(dir_cstr != nullptr);
        const std::string base_dir(dir_cstr);
        const std::string existing_svg = base_dir + "/existing.svg";
        const std::string sentinel = R"(<svg id="preserved">EXISTING_CONTENT</svg>)";
        {
            std::ofstream ofs(existing_svg, std::ios::binary | std::ios::trunc);
            ofs << sentinel;
        }

        ObsServer blocker;
        ServerConfig bcfg;
        const int occupied_port = start_test_server(blocker, bcfg, 19930);

        ObsServer srv;
        ServerConfig ecfg;
        ecfg.host = "127.0.0.1";
        ecfg.port = occupied_port;
        ecfg.emotion_enabled = true;
        ecfg.out_svg_path = existing_svg;
        std::string err;
        CHECK(!srv.start(ecfg, err));
        CHECK(!err.empty() && err.find("bind(") != std::string::npos);
        CHECK(read_file_all(existing_svg) == sentinel);
        srv.stop();
        CHECK(read_file_all(existing_svg) == sentinel);

        blocker.stop();
        std::error_code ec;
        std::filesystem::remove_all(base_dir, ec);
    }

    // Bounded (~200 ms) multi-producer / multi-client concurrency stress test + clean stop()
    {
        ObsServer srv;
        ServerConfig scfg;
        scfg.emotion_enabled = true;
        scfg.camera_enabled = true;
        scfg.auto_frame_enabled = true;
        scfg.reactions_enabled = true;
        const int port = start_test_server(srv, scfg, 19960);

        std::atomic<bool> stop_stress{false};
        const std::vector<uint8_t> frame_jpg = {0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 0x33, 0x44, 0xFF, 0xD9};

        std::thread prod_state([&]() {
            uint64_t seq = 0;
            while (!stop_stress.load(std::memory_order_relaxed)) {
                EmotionState e{};
                e.enabled = true;
                e.visible = (seq % 2 == 0);
                e.emotion = "Happiness";
                e.emoji = "😄";
                e.confidence = 0.85f;
                e.seq = seq;
                srv.publish_emotion(e);

                FramingState f{};
                f.tracking = true;
                f.zoom = 1.0f + 0.01f * static_cast<float>(seq % 50);
                srv.publish_framing(f);

                ReactionState r{};
                r.enabled = true;
                r.active = (seq % 3 == 0);
                r.reaction = ReactionKind::Hearts;
                r.reaction_id = "hearts";
                r.trigger_id = seq;
                srv.publish_reaction(r);

                ++seq;
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
        });

        std::thread prod_video([&]() {
            while (!stop_stress.load(std::memory_order_relaxed)) {
                srv.publish_video(frame_jpg);
                (void)srv.take_calibrate_request();
                (void)srv.take_calibrate_reset_request();
                (void)srv.take_framing_reset_request();
                (void)srv.take_manual_reaction_request();
                std::this_thread::sleep_for(std::chrono::milliseconds(4));
            }
        });

        std::thread http_client([&]() {
            const char* get_paths[] = {"/health", "/api/status", "/api/emotion/state",
                                       "/api/framing/state", "/api/reactions/state", "/snapshot.jpg"};
            size_t idx = 0;
            while (!stop_stress.load(std::memory_order_relaxed)) {
                const std::string resp = http_request(port, "GET", get_paths[idx % 6]);
                CHECK(resp.find("200 OK") != std::string::npos ||
                      resp.find("503 Service Unavailable") != std::string::npos);
                if (idx % 3 == 0) {
                    const std::string pr = http_request(port, "POST", "/api/framing/reset");
                    CHECK(pr.find("200 OK") != std::string::npos);
                }
                ++idx;
            }
        });

        std::thread stream_client([&]() {
            const char* sse_paths[] = {"/api/emotion/events", "/api/framing/events", "/api/reactions/events"};
            size_t idx = 0;
            while (!stop_stress.load(std::memory_order_relaxed)) {
                int sfd = connect_local(port, 1);
                if (sfd >= 0) {
                    const std::string req =
                        std::string("GET ") + sse_paths[idx % 3] + " HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
                    if (::send(sfd, req.data(), req.size(), MSG_NOSIGNAL) == static_cast<ssize_t>(req.size())) {
                        char buf[1024];
                        (void)::recv(sfd, buf, sizeof(buf), 0);
                    }
                    ::close(sfd);
                }
                int vfd = connect_local(port, 1);
                if (vfd >= 0) {
                    const std::string vreq = "GET /video HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
                    if (::send(vfd, vreq.data(), vreq.size(), MSG_NOSIGNAL) == static_cast<ssize_t>(vreq.size())) {
                        char buf[1024];
                        (void)::recv(vfd, buf, sizeof(buf), 0);
                    }
                    ::close(vfd);
                }
                ++idx;
            }
        });

        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        stop_stress.store(true, std::memory_order_relaxed);
        http_client.join();
        stream_client.join();
        prod_state.join();
        prod_video.join();

        const auto s0 = std::chrono::steady_clock::now();
        srv.stop();
        const auto stop_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                 std::chrono::steady_clock::now() - s0)
                                 .count();
        CHECK(stop_ms < 1000);
        CHECK(srv.video_client_count() == 0);
        CHECK(srv.sse_client_count() == 0);
    }
}

void test_cross_site_acao_rebind_and_header_timeouts() {
    // Cross-site loopback-Origin ACAO omission on 405/404/open routes & CORP on protected GET 405s
    {
        ObsServer srv;
        ServerConfig scfg;
        scfg.emotion_enabled = true;
        scfg.camera_enabled = true;
        scfg.auto_frame_enabled = true;
        scfg.reactions_enabled = true;
        const int port = start_test_server(srv, scfg, 19980);

        const std::string xsite_hdr = "Origin: http://localhost:8787\r\nSec-Fetch-Site: cross-site\r\n";
        const std::string same_hdr = "Origin: http://localhost:8787\r\nSec-Fetch-Site: same-origin\r\n";

        for (const char* open_path : {"/health", "/api/status", "/", "/camera", "/emotion",
                                      "/reactions", "/mask", "/emoji/Happiness.svg"}) {
            const std::string rx = http_request(port, "GET", open_path, xsite_hdr);
            CHECK(rx.find("200 OK") != std::string::npos);
            CHECK(rx.find("Access-Control-Allow-Origin:") == std::string::npos);

            const std::string rs = http_request(port, "GET", open_path, same_hdr);
            CHECK(rs.find("200 OK") != std::string::npos);
            CHECK(rs.find("Access-Control-Allow-Origin: http://localhost:8787\r\n") != std::string::npos);

            const std::string r405x = http_request(port, "POST", open_path, xsite_hdr);
            CHECK(r405x.find("405 Method Not Allowed") != std::string::npos);
            CHECK(r405x.find("Access-Control-Allow-Origin:") == std::string::npos);
            CHECK(r405x.find("Cross-Origin-Resource-Policy:") == std::string::npos);
        }

        {
            const std::string r404x = http_request(port, "GET", "/does-not-exist", xsite_hdr);
            CHECK(r404x.find("404 Not Found") != std::string::npos);
            CHECK(r404x.find("Access-Control-Allow-Origin:") == std::string::npos);

            const std::string r404s = http_request(port, "GET", "/does-not-exist", same_hdr);
            CHECK(r404s.find("404 Not Found") != std::string::npos);
            CHECK(r404s.find("Access-Control-Allow-Origin: http://localhost:8787\r\n") != std::string::npos);
        }

        for (const char* prot_get : {"/video", "/stream", "/camera.mjpg", "/snapshot.jpg",
                                     "/api/emotion/events", "/api/framing/events",
                                     "/api/reactions/events", "/events",
                                     "/api/emotion/state", "/api/framing/state",
                                     "/api/reactions/state", "/api/state"}) {
            const std::string r405x = http_request(port, "POST", prot_get, xsite_hdr);
            CHECK(r405x.find("405 Method Not Allowed") != std::string::npos);
            CHECK(r405x.find("Cross-Origin-Resource-Policy: same-site\r\n") != std::string::npos);
            CHECK(r405x.find("Access-Control-Allow-Origin:") == std::string::npos);

            const std::string r405s = http_request(port, "POST", prot_get, same_hdr);
            CHECK(r405s.find("405 Method Not Allowed") != std::string::npos);
            CHECK(r405s.find("Cross-Origin-Resource-Policy: same-site\r\n") != std::string::npos);
            CHECK(r405s.find("Access-Control-Allow-Origin: http://localhost:8787\r\n") != std::string::npos);
        }
        srv.stop();
    }

    // Live-server EADDRINUSE preservation when rebinding to a busy different port,
    // plus successful rebind to a free different port and exact same-port restart
    {
        char dir_tmpl[] = "/tmp/obs_smartcam_rebind_XXXXXX";
        char* dir_cstr = ::mkdtemp(dir_tmpl);
        CHECK(dir_cstr != nullptr);
        const std::string base_dir(dir_cstr);
        const std::string live_svg = base_dir + "/live.svg";
        const std::string failed_svg = base_dir + "/failed.svg";

        ObsServer blocker;
        ServerConfig bcfg;
        const int busy_port = start_test_server(blocker, bcfg, 20010);

        ObsServer srv;
        ServerConfig live_cfg;
        live_cfg.emotion_enabled = true;
        live_cfg.out_svg_path = live_svg;
        const int live_port = start_test_server(srv, live_cfg, busy_port + 2);
        CHECK(std::filesystem::exists(live_svg));
        CHECK(http_request(live_port, "GET", "/health").find("200 OK") != std::string::npos);

        ServerConfig busy_rebind = live_cfg;
        busy_rebind.port = busy_port;
        busy_rebind.out_svg_path = failed_svg;
        std::string err;
        CHECK(!srv.start(busy_rebind, err));
        CHECK(err.find("bind(") != std::string::npos);
        CHECK(srv.base_url() == "http://127.0.0.1:" + std::to_string(live_port) + "/");
        CHECK(!std::filesystem::exists(failed_svg));
        CHECK(http_request(live_port, "GET", "/health").find("200 OK") != std::string::npos);

        ServerConfig new_cfg = live_cfg;
        const int new_port = start_test_server(srv, new_cfg, live_port + 2);
        CHECK(new_port != live_port);
        CHECK(http_request(new_port, "GET", "/health").find("200 OK") != std::string::npos);

        new_cfg.port = new_port;
        CHECK(srv.start(new_cfg, err));
        CHECK(http_request(new_port, "GET", "/health").find("200 OK") != std::string::npos);

        srv.stop();
        blocker.stop();
        std::error_code ec;
        std::filesystem::remove_all(base_dir, ec);
    }

    // Body-less HEAD 431, mid-header EOF 400, HEAD * HTTP/1.1 400, and 500ms first-byte idle timeout
    {
        ObsServer srv;
        ServerConfig scfg;
        const int port = start_test_server(srv, scfg, 20040);

        auto check_zero_body_head = [](const std::string& resp, const char* expected_status) {
            CHECK(resp.find(expected_status) != std::string::npos);
            const size_t sep = resp.find("\r\n\r\n");
            CHECK(sep != std::string::npos && sep + 4 == resp.size());
        };

        std::string huge_head = "HEAD /health HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Pad: ";
        huge_head.append(9000, 'h');
        huge_head += "\r\n\r\n";
        check_zero_body_head(raw_http_request(port, huge_head), "431 Request Header Fields Too Large");

        check_zero_body_head(
            raw_http_request(port, "HEAD /health HTTP/1.1\r\nHost: 127.0.0.1", true),
            "400 Bad Request");

        check_zero_body_head(
            raw_http_request(port, "HEAD * HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"),
            "400 Bad Request");

        const std::string heads_bad =
            raw_http_request(port, "HEADS * HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        CHECK(heads_bad.find("400 Bad Request") != std::string::npos);
        CHECK(heads_bad.find("\r\n\r\nBad Request") != std::string::npos);

        {
            int idle_fd = connect_local(port);
            CHECK(idle_fd >= 0);
            const auto t0 = std::chrono::steady_clock::now();
            char b = 0;
            const ssize_t n = ::recv(idle_fd, &b, 1, 0);
            const auto idle_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                     std::chrono::steady_clock::now() - t0)
                                     .count();
            CHECK(n == 0);
            CHECK(idle_ms >= 400 && idle_ms < 1200);
            ::close(idle_fd);
        }

        {
            int slow_fd = connect_local(port);
            CHECK(slow_fd >= 0);
            const char part1[] = "GET /hea";
            const char part2[] = "lth HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
            CHECK(::send(slow_fd, part1, sizeof(part1) - 1, MSG_NOSIGNAL) ==
                  static_cast<ssize_t>(sizeof(part1) - 1));
            std::this_thread::sleep_for(std::chrono::milliseconds(650));
            CHECK(::send(slow_fd, part2, sizeof(part2) - 1, MSG_NOSIGNAL) ==
                  static_cast<ssize_t>(sizeof(part2) - 1));
            std::string resp;
            char buf[1024];
            while (true) {
                const ssize_t n = ::recv(slow_fd, buf, sizeof(buf), 0);
                if (n <= 0) break;
                resp.append(buf, static_cast<size_t>(n));
            }
            ::close(slow_fd);
            CHECK(resp.find("200 OK") != std::string::npos);
        }

        srv.stop();
    }
}

void test_wildcard_rebind_slow_loris_and_publisher_guards() {
    // Live 127.0.0.1:P <-> 0.0.0.0:P rebind + non-loopback EADDRNOTAVAIL probe preservation
    {
        ObsServer srv;
        ServerConfig cfg;
        cfg.host = "127.0.0.1";
        cfg.emotion_enabled = true;
        cfg.camera_enabled = true;
        cfg.reactions_enabled = true;
        const int port = start_test_server(srv, cfg, 20100);
        CHECK(srv.base_url() == "http://127.0.0.1:" + std::to_string(port) + "/");
        CHECK(http_request(port, "GET", "/health").find("200 OK") != std::string::npos);

        std::string err;
        cfg.host = "0.0.0.0";
        cfg.port = port;
        CHECK(srv.start(cfg, err));
        CHECK(srv.base_url() == "http://0.0.0.0:" + std::to_string(port) + "/");
        CHECK(raw_http_request(port, "GET /health HTTP/1.1\r\nHost: 192.168.1.50:" + std::to_string(port) +
                                         "\r\nConnection: close\r\n\r\n")
                  .find("200 OK") != std::string::npos);

        ServerConfig bad_ip_cfg = cfg;
        bad_ip_cfg.host = "192.0.2.1";
        err.clear();
        CHECK(!srv.start(bad_ip_cfg, err));
        CHECK(err.find("bind(192.0.2.1:" + std::to_string(port) + ") failed:") != std::string::npos);
        CHECK(srv.base_url() == "http://0.0.0.0:" + std::to_string(port) + "/");
        CHECK(raw_http_request(port, "GET /health HTTP/1.1\r\nHost: 192.168.1.50:" + std::to_string(port) +
                                         "\r\nConnection: close\r\n\r\n")
                  .find("200 OK") != std::string::npos);

        cfg.host = "127.0.0.1";
        err.clear();
        CHECK(srv.start(cfg, err));
        CHECK(srv.base_url() == "http://127.0.0.1:" + std::to_string(port) + "/");
        CHECK(http_request(port, "GET", "/health").find("200 OK") != std::string::npos);
        CHECK(raw_http_request(port, "GET /health HTTP/1.1\r\nHost: 192.168.1.50:" + std::to_string(port) +
                                         "\r\nConnection: close\r\n\r\n")
                  .find("403 Forbidden") != std::string::npos);

        srv.stop();
    }

    // 2000ms total-header slow-loris timeout closing incomplete header without blocking /health
    {
        ObsServer srv;
        ServerConfig scfg;
        const int port = start_test_server(srv, scfg, 20140);

        int slow_fd = connect_local(port, 4);
        CHECK(slow_fd >= 0);
        const auto t0 = std::chrono::steady_clock::now();
        const char part1[] = "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Slow: a";
        CHECK(::send(slow_fd, part1, sizeof(part1) - 1, MSG_NOSIGNAL) ==
              static_cast<ssize_t>(sizeof(part1) - 1));

        {
            const auto h0 = std::chrono::steady_clock::now();
            CHECK(http_request(port, "GET", "/health").find("200 OK") != std::string::npos);
            const auto h_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                  std::chrono::steady_clock::now() - h0)
                                  .count();
            CHECK(h_ms < 250);
        }

        std::this_thread::sleep_for(std::chrono::milliseconds(700));
        const char trickle = 'b';
        CHECK(::send(slow_fd, &trickle, 1, MSG_NOSIGNAL) == 1);
        CHECK(http_request(port, "GET", "/health").find("200 OK") != std::string::npos);

        char buf[64];
        const ssize_t n = ::recv(slow_fd, buf, sizeof(buf), 0);
        const auto total_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                  std::chrono::steady_clock::now() - t0)
                                  .count();
        CHECK(n == 0);
        CHECK(total_ms >= 1850 && total_ms < 3500);
        ::close(slow_fd);

        CHECK(http_request(port, "GET", "/health").find("200 OK") != std::string::npos);
        srv.stop();
    }

    // HTTP/1.0 missing-Host + non-loopback Origin on a 0.0.0.0 server returning 403 Forbidden
    {
        ObsServer srv;
        ServerConfig scfg;
        scfg.host = "0.0.0.0";
        scfg.emotion_enabled = true;
        scfg.camera_enabled = true;
        scfg.reactions_enabled = true;
        const int port = start_test_server(srv, scfg, 20180);

        const std::string bad_origin = "Origin: http://192.168.1.50:" + std::to_string(port) + "\r\n";

        const std::string post_resp = raw_http_request(
            port, "POST /api/calibrate HTTP/1.0\r\n" + bad_origin + "\r\n");
        CHECK(post_resp.find("403 Forbidden") != std::string::npos);
        CHECK(post_resp.find(R"({"ok":false,"error":"cross_origin_forbidden"})") != std::string::npos);
        CHECK(post_resp.find("Cross-Origin-Resource-Policy: same-site\r\n") != std::string::npos);
        CHECK(post_resp.find("Access-Control-Allow-Origin:") == std::string::npos);
        CHECK(!srv.take_calibrate_request());

        const std::string state_resp = raw_http_request(
            port, "GET /api/emotion/state HTTP/1.0\r\n" + bad_origin + "\r\n");
        CHECK(state_resp.find("403 Forbidden") != std::string::npos);
        CHECK(state_resp.find(R"({"ok":false,"error":"cross_origin_forbidden"})") != std::string::npos);
        CHECK(state_resp.find("Cross-Origin-Resource-Policy: same-site\r\n") != std::string::npos);
        CHECK(state_resp.find("Access-Control-Allow-Origin:") == std::string::npos);

        const std::string snap_resp = raw_http_request(
            port, "GET /snapshot.jpg HTTP/1.0\r\nOrigin: http://evil.example\r\n\r\n");
        CHECK(snap_resp.find("403 Forbidden") != std::string::npos);
        CHECK(snap_resp.find(R"({"ok":false,"error":"cross_origin_forbidden"})") != std::string::npos);
        CHECK(snap_resp.find("Cross-Origin-Resource-Policy: same-site\r\n") != std::string::npos);
        CHECK(snap_resp.find("Access-Control-Allow-Origin:") == std::string::npos);

        srv.stop();
    }

    // Body-less HEAD 405 responses with Allow: POST and CORP across all 4 POST /api/* endpoints
    {
        ObsServer srv;
        ServerConfig scfg;
        scfg.emotion_enabled = true;
        scfg.camera_enabled = true;
        scfg.reactions_enabled = true;
        const int port = start_test_server(srv, scfg, 20220);

        for (const char* post_path : {"/api/calibrate", "/api/calibrate/reset",
                                      "/api/framing/reset", "/api/reactions/trigger?name=hearts"}) {
            const std::string h405 = http_request(port, "HEAD", post_path);
            CHECK(h405.find("405 Method Not Allowed") != std::string::npos);
            CHECK(h405.find("Allow: POST\r\n") != std::string::npos);
            CHECK(h405.find("Cross-Origin-Resource-Policy: same-site\r\n") != std::string::npos);
            const size_t sep = h405.find("\r\n\r\n");
            CHECK(sep != std::string::npos && sep + 4 == h405.size());
        }
        CHECK(!srv.take_calibrate_request());
        CHECK(!srv.take_calibrate_reset_request());
        CHECK(!srv.take_framing_reset_request());
        CHECK(srv.take_manual_reaction_request() == ReactionKind::None);

        srv.stop();
    }

    // Aligned SSE publisher lifecycle & feature guards (emotion/reactions/framing)
    {
        char dir_tmpl[] = "/tmp/obs_smartcam_pub_guard_XXXXXX";
        char* dir_cstr = ::mkdtemp(dir_tmpl);
        CHECK(dir_cstr != nullptr);
        const std::string base_dir(dir_cstr);
        const std::string out_svg = base_dir + "/disabled.svg";

        ObsServer srv;
        ServerConfig scfg;
        scfg.camera_enabled = false;
        scfg.emotion_enabled = false;
        scfg.reactions_enabled = false;
        scfg.out_svg_path = out_svg;
        const int port = start_test_server(srv, scfg, 20260);

        EmotionState emo{};
        emo.enabled = true;
        emo.visible = true;
        emo.emotion = "Happiness";
        emo.confidence = 0.99f;
        srv.publish_emotion(emo);
        CHECK(!std::filesystem::exists(out_svg));
        for (const char* emo_route : {"/api/emotion/state", "/api/state"}) {
            const std::string emo_state = http_request(port, "GET", emo_route);
            CHECK(emo_state.find("\"enabled\":false") != std::string::npos);
            CHECK(emo_state.find("\"Happiness\"") == std::string::npos);
        }

        ReactionState react{};
        react.enabled = true;
        react.active = true;
        react.reaction = ReactionKind::Fireworks;
        react.reaction_id = "fireworks";
        react.trigger_id = 42;
        srv.publish_reaction(react);
        const std::string react_state = http_request(port, "GET", "/api/reactions/state");
        CHECK(react_state.find("\"enabled\":false") != std::string::npos);
        CHECK(react_state.find("\"fireworks\"") == std::string::npos);

        // Framing publisher must STILL work under --no-camera (preserves /mask motion telemetry)
        FramingState frm{};
        frm.camera_enabled = false;
        frm.auto_frame = false;
        frm.motion_energy = 0.625f;
        srv.publish_framing(frm);
        const std::string frm_state = http_request(port, "GET", "/api/framing/state");
        CHECK(frm_state.find("0.625") != std::string::npos);

        srv.stop();
        CHECK(!srv.wants_video_frame());
        srv.publish_emotion(emo);
        srv.publish_framing(frm);
        srv.publish_reaction(react);
        srv.publish_video({0xFF, 0xD8, 0xFF, 0xD9});
        CHECK(!std::filesystem::exists(out_svg));

        std::error_code ec;
        std::filesystem::remove_all(base_dir, ec);
    }
}

void test_burst_saturation_and_stop_drain() {
    const size_t fds_before = count_open_fds();

    ObsServer srv;
    ServerConfig scfg;
    scfg.emotion_enabled = true;
    scfg.camera_enabled = true;
    scfg.reactions_enabled = true;
    const int port = start_test_server(srv, scfg, 20300);

    constexpr size_t kPinWorkers = 8;
    constexpr size_t kBurstClients = 48; // 8 pinned + 48 burst = 56 > 40 (8 workers + 32 queue)
    const std::string partial_req = "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n";
    const std::string full_req =
        "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";

    std::vector<int> blockers;
    blockers.reserve(kPinWorkers);
    for (size_t i = 0; i < kPinWorkers; ++i) {
        const int fd = connect_local(port, 3);
        CHECK(fd >= 0);
        CHECK(::send(fd, partial_req.data(), partial_req.size(), MSG_NOSIGNAL) ==
              static_cast<ssize_t>(partial_req.size()));
        blockers.push_back(fd);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(40));

    std::vector<int> burst_fds;
    burst_fds.reserve(kBurstClients);
    for (size_t i = 0; i < kBurstClients; ++i) {
        const int fd = connect_local(port, 3);
        CHECK(fd >= 0);
        (void)::send(fd, full_req.data(), full_req.size(), MSG_NOSIGNAL);
        burst_fds.push_back(fd);
    }

    size_t dropped_early = 0;
    // poll() returns at once while any socket is ready, so wait by the clock, not by iterations.
    const auto drop_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(1);
    while (dropped_early < 12 && std::chrono::steady_clock::now() < drop_deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        std::vector<pollfd> pfds(burst_fds.size());
        for (size_t i = 0; i < burst_fds.size(); ++i) {
            pfds[i] = {burst_fds[i], POLLIN, 0};
        }
        (void)::poll(pfds.data(), static_cast<nfds_t>(pfds.size()), 0);
        dropped_early = 0;
        for (const auto& p : pfds) {
            if ((p.revents & (POLLIN | POLLHUP | POLLERR)) != 0) {
                ++dropped_early;
            }
        }
    }
    CHECK(dropped_early >= 8);

    for (int fd : blockers) {
        const char end_hdr[] = "\r\n";
        CHECK(::send(fd, end_hdr, 2, MSG_NOSIGNAL) == 2);
    }
    for (int fd : blockers) {
        std::string resp;
        char buf[1024];
        while (true) {
            const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
            if (n > 0) {
                resp.append(buf, static_cast<size_t>(n));
            } else if (n < 0 && errno == EINTR) {
                continue;
            } else {
                break;
            }
        }
        ::close(fd);
        CHECK(resp.find("200 OK") != std::string::npos);
    }
    blockers.clear();

    size_t burst_ok = 0;
    size_t burst_dropped = 0;
    for (int fd : burst_fds) {
        std::string resp;
        char buf[1024];
        while (true) {
            const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
            if (n > 0) {
                resp.append(buf, static_cast<size_t>(n));
            } else if (n < 0 && errno == EINTR) {
                continue;
            } else {
                break;
            }
        }
        ::close(fd);
        if (resp.empty()) {
            ++burst_dropped;
        } else {
            CHECK(resp.find("200 OK") != std::string::npos);
            ++burst_ok;
        }
    }
    burst_fds.clear();
    CHECK(burst_ok + burst_dropped == kBurstClients);
    CHECK(burst_dropped >= 8);
    CHECK(burst_ok >= 24);

    for (int i = 0; i < 4; ++i) {
        CHECK(http_request(port, "GET", "/health").find("200 OK") != std::string::npos);
    }

    for (size_t i = 0; i < kPinWorkers; ++i) {
        const int fd = connect_local(port, 3);
        CHECK(fd >= 0);
        CHECK(::send(fd, partial_req.data(), partial_req.size(), MSG_NOSIGNAL) ==
              static_cast<ssize_t>(partial_req.size()));
        blockers.push_back(fd);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(30));

    constexpr size_t kDrainClients = 24;
    std::vector<int> drain_fds;
    drain_fds.reserve(kDrainClients);
    for (size_t i = 0; i < kDrainClients; ++i) {
        const int fd = connect_local(port, 3);
        CHECK(fd >= 0);
        (void)::send(fd, full_req.data(), full_req.size(), MSG_NOSIGNAL);
        drain_fds.push_back(fd);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(30));

    const auto s0 = std::chrono::steady_clock::now();
    srv.stop();
    const auto stop_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::steady_clock::now() - s0)
                             .count();
    CHECK(stop_ms < 1000);

    auto close_after_eof = [](const std::vector<int>& fds) {
        char buf[256];
        for (int fd : fds) {
            while (true) {
                const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
                if (n > 0) continue;
                if (n < 0 && errno == EINTR) continue;
                break;
            }
            ::close(fd);
        }
    };
    close_after_eof(blockers);
    close_after_eof(drain_fds);

    CHECK(count_open_fds() == fds_before);
}

} // namespace

int main() {
    test_start_validation();
    test_http_framing_methods_security_and_snapshot();
    test_sse_live_broadcast_eviction_and_stalls();
    test_mjpeg_live_cap_reaping_and_restart_stress();
    test_slow_viewer_gets_recent_frames();
    test_out_svg_live_integration();
    test_host_csrf_graceful_teardown_and_resync();
    test_wildcard_lan_and_disabled_feature_conflicts();
    test_snapshot_concurrency_sse_delta_and_route_edge_cases();
    test_snapshot_freshness_bind_atomicity_and_cors_corp();
    test_head_errors_route_aliases_eaddrinuse_and_stress();
    test_cross_site_acao_rebind_and_header_timeouts();
    test_wildcard_rebind_slow_loris_and_publisher_guards();
    test_burst_saturation_and_stop_drain();

    std::cout << "All ObsServer concurrency, HTTP/SSE/CORS, and SVG security tests passed!\n";
    return 0;
}
