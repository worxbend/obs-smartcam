#include "capture/capture_health.hpp"
#include "capture/jpeg_encoder.hpp"
#include "capture/video_worker.hpp"
#include "features/auto_framer.hpp"
#include "features/background.hpp"
#include "features/frame_motion.hpp"
#include "features/image_resize.hpp"
#include "features/sharpen.hpp"
#include "server/obs_server.hpp"
#include "test_http_helpers.hpp"
#include "shared_frame.hpp"
#include "test_macros.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace ofe;

std::vector<uint8_t> make_blob(int w, int h, int bx, int by, int bw, int bh) {
    std::vector<uint8_t> img(static_cast<size_t>(w) * static_cast<size_t>(h) * 3, 20);
    for (int y = by; y < std::min(h, by + bh); ++y) {
        for (int x = bx; x < std::min(w, bx + bw); ++x) {
            uint8_t* p = &img[(static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 3];
            p[0] = 240;
            p[1] = 240;
            p[2] = 240;
        }
    }
    return img;
}

FaceBox make_center_face() {
    FaceBox center_face{};
    center_face.x1 = 590.0f;
    center_face.y1 = 250.0f;
    center_face.x2 = 690.0f;
    center_face.y2 = 390.0f;
    center_face.score = 0.98f;
    center_face.has_landmarks = true;
    center_face.landmarks = {{{618.0f, 300.0f}, {662.0f, 300.0f}, {640.0f, 326.0f}, {622.0f, 358.0f}, {658.0f, 358.0f}}};
    return center_face;
}

void test_parsers_and_output_dimensions() {
    float ar = 0.0f;
    std::string err;
    CHECK(parse_aspect_ratio("auto", ar, err) && ar == 0.0f);
    CHECK(parse_aspect_ratio("16:9", ar, err) && std::abs(ar - 16.0f / 9.0f) < 1e-4f);
    CHECK(parse_aspect_ratio("1:1", ar, err) && std::abs(ar - 1.0f) < 1e-4f);
    CHECK(parse_aspect_ratio("9:16", ar, err) && std::abs(ar - 9.0f / 16.0f) < 1e-4f);
    CHECK(parse_aspect_ratio("0.2", ar, err) && std::abs(ar - 0.2f) < 1e-5f);
    CHECK(parse_aspect_ratio("5.0", ar, err) && std::abs(ar - 5.0f) < 1e-5f);
    CHECK(!parse_aspect_ratio("0.19", ar, err));
    CHECK(!parse_aspect_ratio("5.01", ar, err));
    CHECK(!parse_aspect_ratio("0:9", ar, err));
    CHECK(!parse_aspect_ratio("bogus", ar, err));
    CHECK(!parse_aspect_ratio("inf:inf", ar, err));
    CHECK(!parse_aspect_ratio("nan", ar, err));
    CHECK(!parse_aspect_ratio("16:9abc", ar, err));
    CHECK(!parse_aspect_ratio("1.5x", ar, err));

    int fw = 0, fh = 0;
    CHECK(parse_frame_size("auto", fw, fh, err) && fw == 0 && fh == 0);
    CHECK(parse_frame_size("720x720", fw, fh, err) && fw == 720 && fh == 720);
    CHECK(!parse_frame_size("10x10", fw, fh, err));
    CHECK(!parse_frame_size("1280", fw, fh, err));
    CHECK(!parse_frame_size("1280x720px", fw, fh, err));
    CHECK(!parse_frame_size("1280x720x2", fw, fh, err));

    int ow = 0, oh = 0;
    compute_output_dimensions(1280, 720, 1.0f, 0, 0, ow, oh);
    CHECK(ow == 720 && oh == 720);
    compute_output_dimensions(1280, 720, 0.0f, 0, 0, ow, oh);
    CHECK(ow == 1280 && oh == 720);

    // Explicit req_w/req_h: exact even sizes, [64..3840]x[64..2160] clamping,
    // odd-to-even rounding, and partial zero/negative fallback
    compute_output_dimensions(1280, 720, 0.0f, 960, 540, ow, oh);
    CHECK(ow == 960 && oh == 540);
    compute_output_dimensions(1280, 720, 1.0f, 960, 540, ow, oh);
    CHECK(ow == 960 && oh == 540);
    // Clamping to [64..3840]x[64..2160]
    compute_output_dimensions(1280, 720, 0.0f, 1, 1, ow, oh);
    CHECK(ow == 64 && oh == 64);
    compute_output_dimensions(1280, 720, 0.0f, 63, 63, ow, oh);
    CHECK(ow == 64 && oh == 64);
    compute_output_dimensions(1280, 720, 0.0f, 64, 64, ow, oh);
    CHECK(ow == 64 && oh == 64);
    compute_output_dimensions(1280, 720, 0.0f, 3840, 2160, ow, oh);
    CHECK(ow == 3840 && oh == 2160);
    compute_output_dimensions(1280, 720, 0.0f, 3841, 2161, ow, oh);
    CHECK(ow == 3840 && oh == 2160);
    compute_output_dimensions(1280, 720, 0.0f, 9000, 5000, ow, oh);
    CHECK(ow == 3840 && oh == 2160);
    // Odd-to-even rounding (always floored to even and >= 64)
    compute_output_dimensions(1280, 720, 0.0f, 65, 65, ow, oh);
    CHECK(ow == 64 && oh == 64);
    compute_output_dimensions(1280, 720, 0.0f, 1281, 721, ow, oh);
    CHECK(ow == 1280 && oh == 720);
    compute_output_dimensions(1280, 720, 0.0f, 3839, 2159, ow, oh);
    CHECK(ow == 3838 && oh == 2158);
    compute_output_dimensions(1280, 720, 0.0f, 721, 1279, ow, oh);
    CHECK(ow == 720 && oh == 1278);
    // Partial zero or negative req_w/req_h falls back to source + target_aspect
    compute_output_dimensions(1280, 720, 0.0f, 960, 0, ow, oh);
    CHECK(ow == 1280 && oh == 720);
    compute_output_dimensions(1280, 720, 1.0f, 960, 0, ow, oh);
    CHECK(ow == 720 && oh == 720);
    compute_output_dimensions(1280, 720, 0.0f, 0, 540, ow, oh);
    CHECK(ow == 1280 && oh == 720);
    compute_output_dimensions(1280, 720, 1.0f, 0, 540, ow, oh);
    CHECK(ow == 720 && oh == 720);
    compute_output_dimensions(1280, 720, 0.0f, -100, 540, ow, oh);
    CHECK(ow == 1280 && oh == 720);
    compute_output_dimensions(1280, 720, 1.0f, 960, -100, ow, oh);
    CHECK(ow == 720 && oh == 720);
    compute_output_dimensions(641, 481, 0.0f, 960, 0, ow, oh);
    CHECK(ow == 640 && oh == 480);
}

FramingResult test_auto_framer_tracking_and_disabled() {
    AutoFrameConfig cfg;
    cfg.face_fill = 0.35f;
    cfg.headroom = 0.40f;
    cfg.min_zoom = 1.0f;
    cfg.max_zoom = 2.5f;
    cfg.smooth_tau_sec = 0.25f;
    cfg.deadzone = 0.05f;
    cfg.lost_hold_ms = 1000;
    AutoFramer framer(cfg);

    // 1280x720 source, face 100x140 (typical face aspect ratio ~0.71) with landmarks
    const FaceBox center_face = make_center_face();
    const auto r0 = framer.update({center_face}, 1280, 720, 1000);
    CHECK(r0.tracked_face_index == 0);
    CHECK(r0.state.tracking);
    CHECK(!r0.state.holding);
    CHECK(std::abs(r0.crop_px.h - 400.0f) < 10.0f);
    CHECK(r0.state.zoom > 1.7f && r0.state.zoom < 1.9f);
    CHECK(r0.state.face_rel.valid);
    CHECK(std::abs(r0.state.face_rel.x - 0.50f) < 0.03f);
    CHECK(std::abs(r0.state.face_rel.y - 0.40f) < 0.03f);

    // Anti-jitter deadzone: tiny 4px wobble must not shift crop
    FaceBox jitter_face = center_face;
    jitter_face.x1 += 4.0f;
    jitter_face.x2 += 4.0f;
    jitter_face.y1 += 2.0f;
    jitter_face.y2 += 2.0f;
    const auto r_jit = framer.update({jitter_face}, 1280, 720, 1033);
    CHECK(std::abs(r_jit.crop_px.x - r0.crop_px.x) < 1e-4f);
    CHECK(std::abs(r_jit.crop_px.y - r0.crop_px.y) < 1e-4f);

    // Smooth critically-damped pan tracking & border clamping (no velocity snap, no overshoot)
    FaceBox right_face{};
    right_face.x1 = 960.0f;
    right_face.y1 = 240.0f;
    right_face.x2 = 1060.0f;
    right_face.y2 = 380.0f;
    right_face.score = 0.97f;
    const FramingResult r_step1 = framer.update({right_face}, 1280, 720, 1066);
    const FramingResult r_step2 = framer.update({right_face}, 1280, 720, 1100);
    CHECK(r_step2.crop_px.x > r_step1.crop_px.x);
    CHECK(r_step2.crop_px.x + r_step2.crop_px.w <= 1280.01f);

    FramingResult r_conv = r_step2;
    for (int t = 1; t <= 80; ++t) {
        r_conv = framer.update({right_face}, 1280, 720, 1100 + t * 33);
    }
    CHECK(r_conv.crop_px.x >= 0.0f);
    CHECK(r_conv.crop_px.x + r_conv.crop_px.w <= 1280.01f);
    CHECK(r_conv.crop_px.x <= right_face.x1 && r_conv.crop_px.x + r_conv.crop_px.w >= right_face.x2);

    // Multi-face continuity
    FaceBox bg_face{};
    bg_face.x1 = 100.0f;
    bg_face.y1 = 100.0f;
    bg_face.x2 = 140.0f;
    bg_face.y2 = 150.0f;
    bg_face.score = 0.99f;
    const auto r_multi = framer.update({bg_face, right_face}, 1280, 720, 3800);
    CHECK(r_multi.tracked_face_index == 1);

    // Face lost hold -> smooth critically-damped zoom out all the way to 1.00x
    const auto r_hold = framer.update({}, 1280, 720, 4200);
    CHECK(r_hold.tracked_face_index == -1);
    CHECK(!r_hold.state.tracking);
    CHECK(r_hold.state.holding);
    CHECK(std::abs(r_hold.crop_px.x - r_multi.crop_px.x) < 1.0f);

    FramingResult r_wide = r_hold;
    for (int t = 1; t <= 120; ++t) {
        r_wide = framer.update({}, 1280, 720, 4900 + t * 33);
    }
    CHECK(!r_wide.state.holding);
    CHECK(r_wide.state.zoom < 1.01f);
    CHECK(r_wide.crop_px.w > 1270.0f);

    // Disabled auto-frame mode returns full aspect-fitted crop at 1.0x
    AutoFrameConfig off_cfg;
    off_cfg.enabled = false;
    off_cfg.target_aspect = 1.0f;
    AutoFramer off_framer(off_cfg);
    const auto r_off = off_framer.update({center_face}, 1280, 720, 100);
    CHECK(!r_off.state.auto_frame);
    CHECK(std::abs(r_off.crop_px.w - 720.0f) < 1.0f);
    CHECK(std::abs(r_off.crop_px.h - 720.0f) < 1.0f);
    CHECK(std::abs(r_off.crop_px.x - 280.0f) < 1.0f);

    return r0;
}

std::vector<uint8_t> test_crop_and_jpeg_encoder() {
    const int sw = 100, sh = 80;
    std::vector<uint8_t> src(sw * sh * 3, 0);
    for (int y = 0; y < sh; ++y) {
        for (int x = 0; x < sw; ++x) {
            uint8_t* p = &src[(y * sw + x) * 3];
            if (x >= 50 && y >= 40) {
                p[0] = 220;
                p[1] = 80;
                p[2] = 40;
            } else {
                p[0] = 10;
                p[1] = 20;
                p[2] = 30;
            }
        }
    }
    std::vector<uint8_t> dst(64 * 64 * 3, 0);
    crop_and_resize_rgb(src.data(), sw, sh, CropRect{52.0f, 42.0f, 46.0f, 36.0f}, dst.data(), 64, 64);
    for (int i = 0; i < 64 * 64; ++i) {
        CHECK(dst[i * 3 + 0] == 220);
        CHECK(dst[i * 3 + 1] == 80);
        CHECK(dst[i * 3 + 2] == 40);
    }

    JpegEncoder enc;
    std::vector<uint8_t> jpg;
    std::string err;
    CHECK(enc.encode_rgb(dst.data(), 64, 64, 85, jpg, err));
    CHECK(jpg.size() > 100);
    CHECK(jpg[0] == 0xFF && jpg[1] == 0xD8);
    CHECK(jpg[jpg.size() - 2] == 0xFF && jpg[jpg.size() - 1] == 0xD9);
    return jpg;
}

void test_obs_server_module_decoupling(const FramingResult& r0, const std::vector<uint8_t>& jpg) {
    // ObsServer with BOTH modules enabled simultaneously
    {
        ObsServer server;
        ServerConfig scfg;
        scfg.emotion_enabled = true;
        scfg.camera_enabled = true;
        scfg.auto_frame_enabled = true;
        const int port = start_test_server(server, scfg);

        server.publish_framing(r0.state);
        EmotionState emo;
        emo.enabled = true;
        emo.visible = true;
        emo.emotion = "Happiness";
        emo.emoji = "😄";
        emo.confidence = 0.91f;
        emo.face_box = r0.state.face;
        emo.framed_box = r0.state.face_rel;
        server.publish_emotion(emo);

        const std::string cam_html = http_request(port, "GET", "/camera");
        CHECK(cam_html.find("200 OK") != std::string::npos);
        CHECK(cam_html.find("OBS Auto-Framed Camera") != std::string::npos);
        CHECK(cam_html.find("/api/framing/events") != std::string::npos);
        CHECK(cam_html.find("/api/emotion/events") == std::string::npos);

        const std::string emo_html = http_request(port, "GET", "/emotion");
        CHECK(emo_html.find("200 OK") != std::string::npos);
        CHECK(emo_html.find("OBS Face Emotion Overlay") != std::string::npos);
        CHECK(emo_html.find("/api/emotion/events") != std::string::npos);

        const std::string fstate = http_request(port, "GET", "/api/framing/state");
        CHECK(fstate.find("\"tracking\":true") != std::string::npos);
        CHECK(fstate.find("\"crop\":{") != std::string::npos);

        const std::string estate = http_request(port, "GET", "/api/emotion/state");
        CHECK(estate.find("\"emotion\":\"Happiness\"") != std::string::npos);
        CHECK(estate.find("\"framed_box\":{") != std::string::npos);

        const std::string status = http_request(port, "GET", "/api/status");
        CHECK(status.find("\"emotion\":true") != std::string::npos);
        CHECK(status.find("\"camera\":true") != std::string::npos);

        CHECK(!server.take_framing_reset_request());
        CHECK(http_request(port, "POST", "/api/framing/reset").find("framing_reset") != std::string::npos);
        CHECK(server.take_framing_reset_request());

        CHECK(!server.wants_video_frame());
        int vfd = connect_local(port);
        CHECK(vfd >= 0);
        const std::string vreq = "GET /video HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
        CHECK(::send(vfd, vreq.data(), vreq.size(), 0) == static_cast<ssize_t>(vreq.size()));

        for (int i = 0; i < 40 && !server.wants_video_frame(); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        CHECK(server.wants_video_frame());
        CHECK(server.video_client_count() == 1);

        server.publish_video(jpg);

        std::string stream_data;
        char sbuf[4096];
        for (int i = 0; i < 20; ++i) {
            const ssize_t n = ::recv(vfd, sbuf, sizeof(sbuf), 0);
            if (n <= 0) break;
            stream_data.append(sbuf, static_cast<size_t>(n));
            if (stream_data.find("--frame\r\n") != std::string::npos &&
                stream_data.size() >= jpg.size() + 180) {
                break;
            }
        }
        CHECK(stream_data.find("multipart/x-mixed-replace; boundary=frame") != std::string::npos);
        CHECK(stream_data.find("Content-Type: image/jpeg") != std::string::npos);
        const std::string soi("\xFF\xD8", 2);
        const std::string eoi("\xFF\xD9", 2);
        CHECK(stream_data.find(soi) != std::string::npos);
        CHECK(stream_data.find(eoi) != std::string::npos);

        const std::string snap_resp = http_request(port, "GET", "/snapshot.jpg");
        CHECK(snap_resp.find("200 OK") != std::string::npos);
        CHECK(snap_resp.find("Content-Type: image/jpeg") != std::string::npos);

        server.stop();
        ::close(vfd);
        CHECK(server.video_client_count() == 0);
    }

    // ObsServer with emotion DISABLED (--no-emotion)
    {
        ObsServer server;
        ServerConfig scfg;
        scfg.emotion_enabled = false;
        scfg.camera_enabled = true;
        scfg.auto_frame_enabled = true;
        const int port = start_test_server(server, scfg);

        const std::string status = http_request(port, "GET", "/api/status");
        CHECK(status.find("\"emotion\":false") != std::string::npos);
        CHECK(status.find("\"camera\":true") != std::string::npos);

        const std::string estate = http_request(port, "GET", "/api/emotion/state");
        CHECK(estate.find("\"enabled\":false") != std::string::npos);

        const std::string cal_resp = http_request(port, "POST", "/api/calibrate");
        CHECK(cal_resp.find("409 Conflict") != std::string::npos);

        server.stop();
    }

    // ObsServer with camera DISABLED (--no-camera)
    {
        ObsServer server;
        ServerConfig scfg;
        scfg.emotion_enabled = true;
        scfg.camera_enabled = false;
        scfg.auto_frame_enabled = false;
        const int port = start_test_server(server, scfg);

        CHECK(http_request(port, "GET", "/video").find("503 Service Unavailable") != std::string::npos);
        CHECK(http_request(port, "GET", "/snapshot.jpg").find("503 Service Unavailable") != std::string::npos);
        CHECK(http_request(port, "POST", "/api/framing/reset").find("409 Conflict") != std::string::npos);
        CHECK(http_request(port, "GET", "/emotion").find("200 OK") != std::string::npos);

        server.stop();
    }
}

void test_motion_telemetry_and_one_euro_safety() {
    const FaceBox center_face = make_center_face();

    // Movement telemetry tracks directional face velocity and decays cleanly at rest
    {
        auto mk_face = [](float cx, float cy, float w, float h) {
            FaceBox f{};
            f.x1 = cx - w * 0.5f;
            f.y1 = cy - h * 0.5f;
            f.x2 = cx + w * 0.5f;
            f.y2 = cy + h * 0.5f;
            f.score = 0.95f;
            return f;
        };
        AutoFrameConfig cfg;
        AutoFramer framer(cfg);
        std::vector<FaceBox> faces = {mk_face(400.0f, 360.0f, 160.0f, 180.0f)};
        int64_t t = 1000;
        const auto r0 = framer.update(faces, 1280, 720, t);
        CHECK(r0.state.motion_energy == 0.0f);

        FramingResult last_move{};
        for (int i = 1; i <= 10; ++i) {
            t += 30;
            faces[0] = mk_face(400.0f + i * 32.0f, 360.0f, 160.0f, 180.0f);
            last_move = framer.update(faces, 1280, 720, t);
        }
        CHECK(last_move.state.motion_vx > 0.25f);
        CHECK(last_move.state.motion_energy > 0.30f);
        const std::string mjson = framing_state_to_json(last_move.state);
        CHECK(mjson.find("\"motion\":{") != std::string::npos);
        CHECK(mjson.find("\"energy\":") != std::string::npos);

        FramingResult rested{};
        for (int i = 0; i < 50; ++i) {
            t += 30;
            rested = framer.update(faces, 1280, 720, t);
        }
        CHECK(std::abs(rested.state.motion_vx) < 0.05f);
        CHECK(rested.state.motion_energy < 0.05f);
    }

    // OneEuroFilter, AutoFramer numerical safety, motion decay & disappearance
    {
        const float kNaN = std::numeric_limits<float>::quiet_NaN();
        const float kInf = std::numeric_limits<float>::infinity();

        OneEuroFilter filt;
        CHECK(filt.filter(kNaN, 0.033f) == 0.0f);
        CHECK(!filt.initialized());
        CHECK(std::abs(filt.filter(0.5f, 0.033f) - 0.5f) < 1e-6f);
        CHECK(std::abs(filt.filter(kNaN, 0.033f) - 0.5f) < 1e-6f);
        CHECK(std::abs(filt.filter(kInf, 0.033f) - 0.5f) < 1e-6f);
        CHECK(std::abs(filt.filter(0.9f, 0.0f) - 0.5f) < 1e-6f);
        CHECK(std::abs(filt.filter(0.9f, kNaN) - 0.5f) < 1e-6f);

        AutoFrameConfig nan_cfg;
        nan_cfg.target_aspect = kNaN;
        nan_cfg.face_fill = kNaN;
        nan_cfg.headroom = kInf;
        nan_cfg.min_zoom = kNaN;
        nan_cfg.max_zoom = kNaN;
        nan_cfg.smooth_tau_sec = kNaN;
        nan_cfg.deadzone = kNaN;
        AutoFramer safe_framer(nan_cfg);
        CHECK(safe_framer.config().target_aspect == 0.0f);

        FaceBox degen{};
        degen.x1 = 200.0f;
        degen.x2 = 200.0f;
        degen.y1 = 100.0f;
        degen.y2 = 200.0f;
        degen.score = 0.99f;
        FaceBox nan_lm = center_face;
        nan_lm.has_landmarks = true;
        nan_lm.landmarks[0].x = kNaN;
        const auto r_bad = safe_framer.update({degen, nan_lm}, 1280, 720, 1000);
        CHECK(r_bad.tracked_face_index == -1);
        CHECK(std::isfinite(r_bad.crop_px.x) && std::isfinite(r_bad.crop_px.w));

        AutoFrameConfig port_cfg;
        port_cfg.target_aspect = 9.0f / 16.0f;
        port_cfg.min_zoom = 1.0f;
        port_cfg.max_zoom = 1.0f;
        AutoFramer port_framer(port_cfg);
        const auto r_port = port_framer.update({center_face}, 1280, 720, 1000);
        CHECK(std::isfinite(r_port.crop_px.x) && r_port.crop_px.x >= 0.0f);
        CHECK(r_port.crop_px.x + r_port.crop_px.w <= 1280.01f);

        AutoFrameConfig mcfg;
        AutoFramer mframer(mcfg);
        FaceBox left_f{200.0f, 250.0f, 340.0f, 430.0f, 0.95f, false, {}};
        FaceBox right_f{900.0f, 250.0f, 1040.0f, 430.0f, 0.95f, false, {}};
        int64_t t = 1000;
        mframer.update({left_f}, 1280, 720, t);
        for (int i = 1; i <= 5; ++i) {
            t += 33;
            FaceBox mv{200.0f + i * 25.0f, 250.0f, 340.0f + i * 25.0f, 430.0f, 0.95f, false, {}};
            mframer.update({mv}, 1280, 720, t);
        }
        FramingResult r_gone{};
        for (int i = 0; i < 40; ++i) {
            t += 33;
            r_gone = mframer.update({}, 1280, 720, t);
        }
        CHECK(r_gone.state.motion_energy < 0.02f);
        t += 33;
        const auto r_reappear = mframer.update({right_f}, 1280, 720, t);
        CHECK(std::abs(r_reappear.state.motion_vx) < 0.05f);
        CHECK(r_reappear.state.motion_energy < 0.05f);

        std::vector<uint8_t> small_src(64 * 64 * 3, 100);
        std::vector<uint8_t> small_dst(32 * 32 * 3, 0);
        crop_and_resize_rgb(small_src.data(), 64, 64, CropRect{kNaN, kInf, kNaN, -kInf},
                            small_dst.data(), 32, 32);
        CHECK(small_dst[0] == 100);

        FramingState nan_fs{};
        nan_fs.zoom = kNaN;
        nan_fs.x = kInf;
        nan_fs.motion_vx = kNaN;
        nan_fs.face.x = kInf;
        const std::string fs_json = framing_state_to_json(nan_fs);
        CHECK(fs_json.find("nan") == std::string::npos);
        CHECK(fs_json.find("inf") == std::string::npos);
    }
}

void test_frame_motion_meter() {
    FrameMotionMeter meter;
    const auto f0 = make_blob(128, 72, 16, 20, 24, 32);
    const auto f1 = make_blob(128, 72, 32, 20, 24, 32);
    const auto f2 = make_blob(128, 72, 48, 20, 24, 32);
    const auto f3 = make_blob(128, 72, 64, 20, 24, 32);

    const auto s0 = meter.update(f0.data(), 128, 72, 1000);
    CHECK(s0.energy == 0.0f && s0.vx == 0.0f && s0.vy == 0.0f);

    const auto s1 = meter.update(f1.data(), 128, 72, 1033);
    CHECK(s1.energy > 0.1f);

    const auto s2 = meter.update(f2.data(), 128, 72, 1066);
    CHECK(s2.energy > 0.2f && s2.vx > 0.15f);

    // Duplicate timestamp must NOT spike velocity
    const auto s_dup = meter.update(f3.data(), 128, 72, 1066);
    CHECK(std::abs(s_dup.vx - s2.vx) < 1e-4f);

    // Static frame clears has_centroid immediately so a jump to far left does not spike negative vx
    const auto s_static = meter.update(f2.data(), 128, 72, 1100);
    const auto f_far_left = make_blob(128, 72, 4, 20, 24, 32);
    const auto s_jump = meter.update(f_far_left.data(), 128, 72, 1133);
    CHECK(s_jump.vx >= 0.0f);
    (void)s_static;

    // Large stall (> 0.35s) clears centroid and decays without spiking
    const auto s_stall = meter.update(f0.data(), 128, 72, 2000);
    CHECK(s_stall.energy < s_jump.energy);

    // Resolution change resets state cleanly
    const auto f_small = make_blob(64, 36, 10, 10, 16, 16);
    const auto s_res = meter.update(f_small.data(), 64, 36, 2033);
    CHECK(s_res.energy == 0.0f && s_res.vx == 0.0f && s_res.vy == 0.0f);

    // Static noise gate: luma changes < 0.038 produce 0 energy & 0 velocity
    meter.reset();
    std::vector<uint8_t> quiet_a(128 * 72 * 3, 100);
    std::vector<uint8_t> quiet_b(128 * 72 * 3, 108);
    (void)meter.update(quiet_a.data(), 128, 72, 3000);
    const auto s_noise = meter.update(quiet_b.data(), 128, 72, 3033);
    CHECK(s_noise.energy == 0.0f && s_noise.vx == 0.0f && s_noise.vy == 0.0f);

    // Directional pan: left (vx < 0), down (vy > 0), up (vy < 0)
    meter.reset();
    (void)meter.update(make_blob(128, 72, 80, 20, 24, 32).data(), 128, 72, 4000);
    (void)meter.update(make_blob(128, 72, 60, 20, 24, 32).data(), 128, 72, 4033);
    const auto s_left = meter.update(make_blob(128, 72, 40, 20, 24, 32).data(), 128, 72, 4066);
    CHECK(s_left.vx < -0.15f && s_left.energy > 0.1f);

    meter.reset();
    (void)meter.update(make_blob(128, 72, 48, 4, 28, 20).data(), 128, 72, 5000);
    (void)meter.update(make_blob(128, 72, 48, 22, 28, 20).data(), 128, 72, 5033);
    const auto s_down = meter.update(make_blob(128, 72, 48, 40, 28, 20).data(), 128, 72, 5066);
    CHECK(s_down.vy > 0.15f && s_down.energy > 0.1f);

    meter.reset();
    (void)meter.update(make_blob(128, 72, 48, 44, 28, 20).data(), 128, 72, 6000);
    (void)meter.update(make_blob(128, 72, 48, 26, 28, 20).data(), 128, 72, 6033);
    const auto s_up = meter.update(make_blob(128, 72, 48, 8, 28, 20).data(), 128, 72, 6066);
    CHECK(s_up.vy < -0.15f && s_up.energy > 0.1f);

    // Backwards timestamp guard, null/undersized input safety, and exact 32x18 grid boundary
    const auto s_back = meter.update(make_blob(128, 72, 48, 44, 28, 20).data(), 128, 72, 6000);
    CHECK(std::abs(s_back.vy - s_up.vy) < 1e-4f);
    const auto s_null = meter.update(nullptr, 128, 72, 6100);
    CHECK(s_null.energy == 0.0f && s_null.vx == 0.0f && s_null.vy == 0.0f);
    std::vector<uint8_t> tiny_rgb(16 * 16 * 3, 255);
    const auto s_tiny = meter.update(tiny_rgb.data(), 16, 16, 6133);
    CHECK(s_tiny.energy == 0.0f && s_tiny.vx == 0.0f && s_tiny.vy == 0.0f);

    // Exact 32x18 boundary: 31x18 and 32x17 rejected; 32x18 accepted and measures motion
    meter.reset();
    std::vector<uint8_t> b31x18(31 * 18 * 3, 240);
    std::vector<uint8_t> b32x17(32 * 17 * 3, 240);
    const auto s_31x18 = meter.update(b31x18.data(), 31, 18, 7000);
    CHECK(s_31x18.energy == 0.0f && s_31x18.vx == 0.0f && s_31x18.vy == 0.0f);
    const auto s_32x17 = meter.update(b32x17.data(), 32, 17, 7033);
    CHECK(s_32x17.energy == 0.0f && s_32x17.vx == 0.0f && s_32x17.vy == 0.0f);

    const auto g0 = make_blob(32, 18, 2, 4, 8, 10);
    const auto g1 = make_blob(32, 18, 12, 4, 8, 10);
    const auto g2 = make_blob(32, 18, 22, 4, 8, 10);
    CHECK(meter.update(g0.data(), 32, 18, 7100).energy == 0.0f);
    const auto s_32_1 = meter.update(g1.data(), 32, 18, 7133);
    const auto s_32_2 = meter.update(g2.data(), 32, 18, 7166);
    CHECK(s_32_1.energy > 0.1f);
    CHECK(s_32_2.energy > 0.1f && s_32_2.vx > 0.15f);

    // Diagonal down-right motion, zero-snap decay, and diagonal up-left motion
    {
        FrameMotionMeter dm;
        FrameMotionSample dr{};
        for (int step = 0; step < 5; ++step) {
            const auto f = make_blob(128, 72, 10 + step * 16, 4 + step * 10, 24, 20);
            dr = dm.update(f.data(), 128, 72, 1000 + step * 33);
        }
        CHECK(dr.energy > 0.15f && dr.vx > 0.15f && dr.vy > 0.15f);

        const auto still_frame = make_blob(128, 72, 74, 44, 24, 20);
        FrameMotionSample decayed = dr;
        for (int k = 1; k <= 150; ++k) {
            decayed = dm.update(still_frame.data(), 128, 72, 1132 + k * 33);
        }
        CHECK(decayed.energy == 0.0f && decayed.vx == 0.0f && decayed.vy == 0.0f);

        dm.reset();
        FrameMotionSample ul{};
        for (int step = 0; step < 5; ++step) {
            const auto f = make_blob(128, 72, 84 - step * 16, 48 - step * 10, 24, 20);
            ul = dm.update(f.data(), 128, 72, 9000 + step * 33);
        }
        CHECK(ul.energy > 0.15f && ul.vx < -0.15f && ul.vy < -0.15f);
    }

    meter.reset();
}

void test_rounding_stalls_and_degenerate_inputs() {
    // Float32 rounding aspect ratios & >350ms stalls in AutoFramer
    {
        struct AspectCase {
            int w;
            int h;
            float ar;
        };
        const AspectCase cases[] = {
            {1280, 720, 2.09f},
            {640, 480, 2.13f},
            {1280, 720, 2.39f},
            {640, 480, 0.5625f},
            {1920, 1080, 1.0f},
        };
        for (const auto& ac : cases) {
            for (bool enabled : {true, false}) {
                AutoFrameConfig c;
                c.enabled = enabled;
                c.target_aspect = ac.ar;
                c.min_zoom = 1.0f;
                c.max_zoom = 2.4f;
                AutoFramer f(c);
                FaceBox fb{ac.w * 0.4f, ac.h * 0.3f, ac.w * 0.55f, ac.h * 0.55f, 0.96f, false, {}};
                for (int step = 0; step < 5; ++step) {
                    const auto r = f.update({fb}, ac.w, ac.h, 1000 + step * 33);
                    CHECK(std::isfinite(r.crop_px.x) && std::isfinite(r.crop_px.y));
                    CHECK(std::isfinite(r.crop_px.w) && std::isfinite(r.crop_px.h));
                    CHECK(r.crop_px.x >= 0.0f && r.crop_px.y >= 0.0f);
                    CHECK(r.crop_px.w > 0.0f && r.crop_px.h > 0.0f);
                    CHECK(r.crop_px.x + r.crop_px.w <= static_cast<float>(ac.w) + 1e-2f);
                    CHECK(r.crop_px.y + r.crop_px.h <= static_cast<float>(ac.h) + 1e-2f);
                    CHECK(std::isfinite(r.state.zoom) && r.state.zoom >= 0.99f);
                }
            }
            int cw = 0, ch = 0;
            compute_output_dimensions(ac.w, ac.h, ac.ar, 0, 0, cw, ch);
            CHECK(cw >= 64 && ch >= 64 && (cw % 2 == 0) && (ch % 2 == 0));
        }

        // >350ms stall while face is continuously present must decay motion (never spike!)
        AutoFrameConfig mcfg;
        AutoFramer stall_framer(mcfg);
        FaceBox f_left{200.0f, 250.0f, 340.0f, 430.0f, 0.95f, false, {}};
        FaceBox f_right{920.0f, 250.0f, 1060.0f, 430.0f, 0.95f, false, {}};
        int64_t t = 1000;
        stall_framer.update({f_left}, 1280, 720, t);
        FramingResult before_stall{};
        for (int i = 1; i <= 6; ++i) {
            t += 33;
            FaceBox mv{200.0f + i * 24.0f, 250.0f, 340.0f + i * 24.0f, 430.0f, 0.95f, false, {}};
            before_stall = stall_framer.update({mv}, 1280, 720, t);
        }
        CHECK(before_stall.state.motion_energy > 0.15f);

        t += 500;
        const auto after_stall = stall_framer.update({f_right}, 1280, 720, t);
        CHECK(after_stall.state.motion_energy < before_stall.state.motion_energy);
        CHECK(after_stall.state.motion_vx < before_stall.state.motion_vx + 1e-4f);

        // Multi-second (3.5s) disappearance and reappearance resets pre-filters & produces zero velocity spike
        FramingResult gone{};
        for (int i = 0; i < 105; ++i) {
            t += 33;
            gone = stall_framer.update({}, 1280, 720, t);
        }
        CHECK(gone.state.motion_energy == 0.0f);
        CHECK(gone.state.motion_vx == 0.0f && gone.state.motion_vy == 0.0f);
        t += 33;
        const auto reappear = stall_framer.update({f_left}, 1280, 720, t);
        CHECK(reappear.tracked_face_index == 0);
        CHECK(std::abs(reappear.state.motion_vx) < 1e-3f && reappear.state.motion_energy < 1e-3f);

        // AutoFramer::reset() zeroes motion & unlocks deadzones
        stall_framer.reset();
        t += 33;
        const auto post_reset = stall_framer.update({f_right}, 1280, 720, t);
        CHECK(post_reset.tracked_face_index == 0);
        CHECK(post_reset.state.motion_energy == 0.0f);
    }

    // OneEuroFilter, degenerate FaceBox/CropRect, and crop_and_resize_rgb edge cases
    {
        const float kNaN = std::numeric_limits<float>::quiet_NaN();
        const float kInf = std::numeric_limits<float>::infinity();

        OneEuroFilter oe(0.55f, 2.5f, 1.0f);
        CHECK(oe.filter(0.25f, 0.0f) == 0.25f);
        CHECK(oe.initialized());
        CHECK(oe.filter(kNaN, 0.033f) == 0.25f);
        CHECK(oe.filter(0.99f, kNaN) == 0.25f);
        CHECK(oe.filter(0.99f, -0.05f) == 0.25f);
        CHECK(oe.filter(0.99f, 1e-6f) == 0.25f);
        CHECK(oe.filter(0.99f, kInf) == 0.25f);
        CHECK(oe.filter(0.99f, -kInf) == 0.25f);
        CHECK(oe.filter(-kInf, 0.033f) == 0.25f);
        const float stepped = oe.filter(0.75f, 0.033f);
        CHECK(stepped > 0.25f && stepped < 0.75f);
        oe.reset();
        CHECK(!oe.initialized());
        CHECK(oe.filter(0.80f, 0.033f) == 0.80f);

        AutoFramer f;
        FaceBox inv_box{300.0f, 200.0f, 250.0f, 250.0f, 0.99f, false, {}};
        FaceBox nan_box{kNaN, 200.0f, 300.0f, 300.0f, 0.99f, false, {}};
        FaceBox neg_score{200.0f, 200.0f, 300.0f, 300.0f, -0.1f, false, {}};
        FaceBox inf_box{kInf, 200.0f, 300.0f, 300.0f, 0.99f, false, {}};
        FaceBox good_box{500.0f, 250.0f, 620.0f, 390.0f, 0.80f, false, {}};
        const auto r_mix = f.update({inv_box, nan_box, neg_score, inf_box, good_box}, 1280, 720, 1000);
        CHECK(r_mix.tracked_face_index == 4);

        std::vector<uint8_t> srgb(64 * 48 * 3, 77);
        std::vector<uint8_t> drgb(64 * 48 * 3, 0);
        crop_and_resize_rgb(nullptr, 64, 48, CropRect{0, 0, 64, 48}, drgb.data(), 64, 48);
        crop_and_resize_rgb(srgb.data(), 64, 48, CropRect{0, 0, 64, 48}, nullptr, 64, 48);
        crop_and_resize_rgb(srgb.data(), 0, 48, CropRect{0, 0, 64, 48}, drgb.data(), 64, 48);
        crop_and_resize_rgb(srgb.data(), 64, 48, CropRect{0, 0, 64, 48}, drgb.data(), 64, 0);
        CHECK(drgb[0] == 0);

        for (size_t i = 0; i < srgb.size(); ++i) srgb[i] = static_cast<uint8_t>(i & 0xFF);
        crop_and_resize_rgb(srgb.data(), 64, 48, CropRect{0.0f, 0.0f, 64.0f, 48.0f}, drgb.data(), 64, 48);
        CHECK(drgb == srgb);

        std::vector<uint8_t> small_out(16 * 16 * 3, 0);
        std::fill(srgb.begin(), srgb.end(), 123);
        crop_and_resize_rgb(srgb.data(), 64, 48, CropRect{-100.0f, -50.0f, 0.0f, -10.0f}, small_out.data(), 16, 16);
        CHECK(small_out[0] == 123);
        crop_and_resize_rgb(srgb.data(), 64, 48, CropRect{999.0f, 999.0f, 5000.0f, 5000.0f}, small_out.data(), 16, 16);
        CHECK(small_out[0] == 123);
    }
}

void test_async_video_worker_and_jpeg_edges() {
    // AsyncVideoWorker rapid start/submit/stop cycles & undersized buffer rejection
    {
        ObsServer srv;
        ServerConfig scfg;
        scfg.camera_enabled = true;
        scfg.emotion_enabled = false;
        scfg.reactions_enabled = false;
        const int port = start_test_server(srv, scfg);

        AsyncVideoWorker worker;
        CHECK(!worker.start(nullptr, 64, 48, 85));
        CHECK(!worker.start(&srv, 0, 48, 85));
        CHECK(!worker.start(&srv, 64, -1, 85));
        CHECK(!worker.start(&srv, -8, -8, 85));
        CHECK(!worker.is_running());

        std::vector<uint8_t> valid_rgb(64 * 48 * 3, 160);
        std::vector<uint8_t> undersized_rgb(64 * 48 * 3 - 1, 90);
        worker.submit(shared_frame(valid_rgb, 64, 48), CropRect{0, 0, 64, 48});

        CHECK(worker.start(&srv, 64, 48, 85));
        CHECK(worker.is_running());
        worker.submit(shared_frame(undersized_rgb, 64, 48), CropRect{0, 0, 64, 48});
        worker.submit(shared_frame(valid_rgb, 0, 48), CropRect{0, 0, 64, 48});
        worker.submit(shared_frame(valid_rgb, 64, -4), CropRect{0, 0, 64, 48});
        worker.submit(shared_frame(valid_rgb, 64, 48), CropRect{0, 0, 64, 48});
        bool snap_ok = false;
        for (int i = 0; i < 40; ++i) {
            const std::string resp = http_request(port, "GET", "/snapshot.jpg");
            if (resp.find("200 OK") != std::string::npos &&
                resp.find("Content-Type: image/jpeg") != std::string::npos) {
                snap_ok = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        CHECK(snap_ok);
        CHECK(worker.encode_error_count() == 0);

        for (int iter = 0; iter < 30; ++iter) {
            CHECK(worker.start(&srv, 32, 24, 80));
            worker.submit(shared_frame(undersized_rgb, 64, 48), CropRect{0, 0, 64, 48});
            worker.submit(shared_frame(valid_rgb, 64, 48), CropRect{0, 0, 64, 48});
            worker.stop();
            CHECK(!worker.is_running());
        }

        // Concurrent submit()/stop() stress test (verified under TSan and ASan/UBSan):
        // multiple producer threads hammer submit() across stop() boundaries.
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

        // Multi-threaded submit() vs stop()/start() lifecycle stress test (TSan-safe):
        // producer threads continuously hammer submit() across stop(), start(), and in-place
        // dimension-changing start() restarts without pausing between lifecycle transitions.
        {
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
            bool post_stress_ok = false;
            for (int i = 0; i < 40; ++i) {
                const std::string resp = http_request(port, "GET", "/snapshot.jpg");
                if (resp.find("200 OK") != std::string::npos &&
                    resp.find("Content-Type: image/jpeg") != std::string::npos) {
                    post_stress_ok = true;
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
            CHECK(post_stress_ok);
            worker.stop();
            CHECK(!worker.is_running());
            CHECK(worker.encode_error_count() == 0);
        }
        srv.stop();
    }

    // JpegEncoder edge cases (invalid dims, quality clamping, buffer grow & shrink reuse, reset)
    {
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
}

void test_numeric_and_ubsan_hardening() {
    const FaceBox center_face = make_center_face();
    const float kNaN = std::numeric_limits<float>::quiet_NaN();
    const float kInf = std::numeric_limits<float>::infinity();
    constexpr int64_t kI64Min = std::numeric_limits<int64_t>::min();
    constexpr int64_t kI64Max = std::numeric_limits<int64_t>::max();

    // compute_output_dimensions safely handles NaN/Inf/extreme aspect ratios & src_w <= 0
    {
        int ow2 = 0, oh2 = 0;
        compute_output_dimensions(1280, 720, kNaN, 0, 0, ow2, oh2);
        CHECK(ow2 == 1280 && oh2 == 720);
        compute_output_dimensions(1280, 720, kInf, 0, 0, ow2, oh2);
        CHECK(ow2 == 1280 && oh2 == 720);
        compute_output_dimensions(1280, 720, 0.2f, 0, 0, ow2, oh2);
        CHECK(ow2 == 144 && oh2 == 720);
        compute_output_dimensions(1280, 720, 5.0f, 0, 0, ow2, oh2);
        CHECK(ow2 == 1280 && oh2 == 256);
        compute_output_dimensions(1280, 720, 1e-9f, 0, 0, ow2, oh2);
        CHECK(ow2 >= 64 && oh2 == 720 && ow2 == 144);
        compute_output_dimensions(1280, 720, 1e9f, 0, 0, ow2, oh2);
        CHECK(ow2 == 1280 && oh2 == 256);
        compute_output_dimensions(0, -10, 1.0f, 0, 0, ow2, oh2);
        CHECK(ow2 == 64 && oh2 == 64);

        for (float test_ar : {kInf, 0.05f, 0.2f, 5.0f, 20.0f}) {
            AutoFrameConfig acfg;
            acfg.target_aspect = test_ar;
            AutoFramer af(acfg);
            if (!std::isfinite(test_ar)) {
                CHECK(af.config().target_aspect == 0.0f);
            } else {
                CHECK(af.config().target_aspect >= 0.2f && af.config().target_aspect <= 5.0f);
            }
            const auto ra = af.update({center_face}, 1280, 720, 1000);
            CHECK(std::isfinite(ra.crop_px.x) && std::isfinite(ra.crop_px.y));
            CHECK(std::isfinite(ra.crop_px.w) && std::isfinite(ra.crop_px.h));
            CHECK(ra.crop_px.x >= 0.0f && ra.crop_px.y >= 0.0f);
            CHECK(ra.crop_px.x + ra.crop_px.w <= 1280.01f);
            CHECK(ra.crop_px.y + ra.crop_px.h <= 720.01f);
            CHECK(std::isfinite(ra.state.zoom) && ra.state.zoom >= 0.99f);
        }

        for (bool en : {true, false}) {
            AutoFrameConfig zcfg;
            zcfg.enabled = en;
            AutoFramer zf(zcfg);
            const auto rz0 = zf.update({center_face}, 0, 720, 1000);
            const auto rz1 = zf.update({center_face}, -100, -50, 1033);
            for (const auto& rz : {rz0, rz1}) {
                CHECK(std::isfinite(rz.crop_px.x) && std::isfinite(rz.crop_px.y));
                CHECK(std::isfinite(rz.crop_px.w) && std::isfinite(rz.crop_px.h));
                CHECK(std::isfinite(rz.state.x) && std::isfinite(rz.state.y));
                CHECK(std::isfinite(rz.state.w) && std::isfinite(rz.state.h));
                CHECK(std::isfinite(rz.state.zoom));
                CHECK(std::isfinite(rz.state.motion_energy));
            }
        }
    }

    // Mid-tracking resolution change, lost_hold_ms overflow safety, occlusion face_dt, portrait spike rejection
    {
        AutoFrameConfig rcfg;
        AutoFramer res_framer(rcfg);
        FaceBox f720{580.0f, 240.0f, 700.0f, 380.0f, 0.98f, false, {}};
        const auto r1 = res_framer.update({f720}, 1280, 720, 1000);
        const auto r2 = res_framer.update({f720}, 1280, 720, 1033);
        CHECK(r1.state.tracking && r2.state.tracking);

        FaceBox f480{260.0f, 160.0f, 360.0f, 280.0f, 0.98f, false, {}};
        const auto r3 = res_framer.update({f480}, 640, 480, 1066);
        CHECK(r3.state.tracking);
        CHECK(r3.crop_px.x >= 0.0f && r3.crop_px.y >= 0.0f);
        CHECK(r3.crop_px.x + r3.crop_px.w <= 640.01f);
        CHECK(r3.crop_px.y + r3.crop_px.h <= 480.01f);
        CHECK(std::isfinite(r3.state.zoom) && r3.state.zoom >= 0.99f);
        CHECK(std::abs(r3.state.motion_vx) < 0.05f);

        FaceBox f1080{860.0f, 380.0f, 1060.0f, 620.0f, 0.98f, false, {}};
        const auto r4 = res_framer.update({f1080}, 1920, 1080, 1100);
        CHECK(r4.state.tracking);
        CHECK(r4.crop_px.x >= 0.0f && r4.crop_px.y >= 0.0f);
        CHECK(r4.crop_px.x + r4.crop_px.w <= 1920.01f);
        CHECK(r4.crop_px.y + r4.crop_px.h <= 1080.01f);

        AutoFrameConfig huge_lost;
        huge_lost.lost_hold_ms = kI64Max;
        AutoFramer hf(huge_lost);
        CHECK(hf.config().lost_hold_ms == 600000);
        const auto r_nof1 = hf.update({}, 1280, 720, 1000);
        const auto r_nof2 = hf.update({}, 1280, 720, 1033);
        CHECK(!r_nof1.state.holding && !r_nof2.state.holding);
        const int64_t near_max = kI64Max - 100;
        const auto r_nm1 = hf.update({center_face}, 1280, 720, near_max);
        const auto r_nm2 = hf.update({}, 1280, 720, near_max + 33);
        CHECK(r_nm1.state.tracking && r_nm2.state.holding);

        // Long disappearance (> lost_hold_ms) resets pre-filters BEFORE +/-18% scale clamp
        {
            AutoFrameConfig dcfg;
            dcfg.face_fill = 0.35f;
            dcfg.min_zoom = 1.0f;
            dcfg.max_zoom = 3.0f;
            dcfg.smooth_tau_sec = 0.05f;
            dcfg.deadzone = 0.0f;
            dcfg.lost_hold_ms = 500;
            AutoFramer rf(dcfg);

            FaceBox small_f{600.0f, 300.0f, 680.0f, 400.0f, 0.98f, false, {}};
            rf.update({small_f}, 1280, 720, 1000);
            for (int t = 1033; t <= 1700; t += 33) {
                rf.update({}, 1280, 720, t);
            }
            FaceBox big_f{540.0f, 235.0f, 740.0f, 485.0f, 0.98f, false, {}};
            auto r_re = rf.update({big_f}, 1280, 720, 1733);
            for (int k = 1; k <= 30; ++k) {
                r_re = rf.update({big_f}, 1280, 720, 1733 + k * 33);
            }
            CHECK(r_re.crop_px.h > 650.0f);
        }

        // 500ms occlusion uses face_dt=0.50s (>= 0.15s)
        {
            AutoFrameConfig scfg;
            scfg.face_fill = 0.35f;
            scfg.min_zoom = 1.0f;
            scfg.max_zoom = 3.0f;
            scfg.smooth_tau_sec = 0.05f;
            scfg.deadzone = 0.0f;
            scfg.lost_hold_ms = 2000;
            AutoFramer sf_occ(scfg);
            AutoFramer sf_cont(scfg);

            FaceBox small_f{600.0f, 300.0f, 680.0f, 400.0f, 0.98f, false, {}};
            FaceBox big_f{540.0f, 235.0f, 740.0f, 485.0f, 0.98f, false, {}};
            const auto g0 = sf_occ.update({small_f}, 1280, 720, 1000);
            sf_cont.update({small_f}, 1280, 720, 1000);
            for (int k = 1; k <= 15; ++k) {
                sf_occ.update({}, 1280, 720, 1000 + k * 33);
                sf_cont.update({small_f}, 1280, 720, 1000 + k * 33);
            }
            auto r_occ = sf_occ.update({big_f}, 1280, 720, 1500);
            auto r_cont = sf_cont.update({big_f}, 1280, 720, 1500);
            for (int k = 1; k <= 4; ++k) {
                r_occ = sf_occ.update({big_f}, 1280, 720, 1500 + k * 33);
                r_cont = sf_cont.update({big_f}, 1280, 720, 1500 + k * 33);
            }
            CHECK(r_occ.crop_px.h > g0.crop_px.h + 40.0f);
            CHECK(r_occ.crop_px.h > r_cont.crop_px.h + 15.0f);
        }

        // Portrait (9:16) width-constrained crop rejects single-frame box_w outlier spike
        {
            AutoFrameConfig pcfg;
            pcfg.target_aspect = 9.0f / 16.0f;
            pcfg.face_fill = 0.34f;
            pcfg.min_zoom = 1.0f;
            pcfg.max_zoom = 3.0f;
            pcfg.smooth_tau_sec = 0.10f;
            pcfg.deadzone = 0.0f;
            AutoFramer pf(pcfg);

            FaceBox normal_f{570.0f, 290.0f, 710.0f, 410.0f, 0.98f, false, {}};
            const auto p0 = pf.update({normal_f}, 1280, 720, 1000);
            const auto p1 = pf.update({normal_f}, 1280, 720, 1033);
            FaceBox spike_f{465.0f, 290.0f, 815.0f, 410.0f, 0.98f, false, {}};
            const auto p_spike = pf.update({spike_f}, 1280, 720, 1066);
            CHECK(p_spike.crop_px.h - p1.crop_px.h < 25.0f);
            (void)p0;
        }
    }

    // FrameMotionMeter backwards timestamp preservation, smoothstep01 & blend_frame_motion
    {
        FrameMotionMeter meter;
        std::vector<uint8_t> dark(128 * 72 * 3, 20);
        std::vector<uint8_t> bright(128 * 72 * 3, 240);

        (void)meter.update(dark.data(), 128, 72, 1000);
        CHECK(meter.update(dark.data(), 128, 72, 1033).energy == 0.0f);
        CHECK(meter.update(bright.data(), 128, 72, 990).energy == 0.0f);
        CHECK(meter.update(dark.data(), 128, 72, 1066).energy == 0.0f);

        CHECK(smoothstep01(0.0f, 1.0f, -0.5f) == 0.0f);
        CHECK(smoothstep01(0.0f, 1.0f, 0.0f) == 0.0f);
        CHECK(std::abs(smoothstep01(0.0f, 1.0f, 0.5f) - 0.5f) < 1e-6f);
        CHECK(smoothstep01(0.0f, 1.0f, 1.0f) == 1.0f);
        CHECK(smoothstep01(0.0f, 1.0f, 2.0f) == 1.0f);
        CHECK(smoothstep01(0.5f, 0.5f, 0.4f) == 0.0f);
        CHECK(smoothstep01(0.5f, 0.5f, 0.5f) == 1.0f);
        CHECK(smoothstep01(kNaN, 1.0f, 0.5f) == 0.0f);
        CHECK(smoothstep01(0.0f, 1.0f, kNaN) == 0.0f);

        FramingState st_still{};
        FrameMotionSample body_wave{0.8f, 0.75f, -0.25f};
        blend_frame_motion(st_still, body_wave);
        CHECK(std::abs(st_still.motion_energy - 0.8f) < 1e-5f);
        CHECK(std::abs(st_still.motion_vx - 0.6f) < 1e-5f);
        CHECK(std::abs(st_still.motion_vy - (-0.2f)) < 1e-5f);

        FramingState st_face{};
        st_face.motion_energy = 0.5f;
        st_face.motion_vx = -0.6f;
        st_face.motion_vy = 0.0f;
        blend_frame_motion(st_face, body_wave);
        CHECK(std::abs(st_face.motion_energy - 0.8f) < 1e-5f);
        CHECK(std::abs(st_face.motion_vx - (-0.6f)) < 1e-5f);

        FramingState st_nan{};
        st_nan.motion_energy = kNaN;
        st_nan.motion_vx = kInf;
        st_nan.motion_vy = -kInf;
        FrameMotionSample body_nan{kNaN, kInf, kNaN};
        blend_frame_motion(st_nan, body_nan);
        CHECK(std::isfinite(st_nan.motion_energy) && st_nan.motion_energy >= 0.0f && st_nan.motion_energy <= 1.0f);
        CHECK(std::isfinite(st_nan.motion_vx) && st_nan.motion_vx >= -1.0f && st_nan.motion_vx <= 1.0f);
        CHECK(std::isfinite(st_nan.motion_vy) && st_nan.motion_vy >= -1.0f && st_nan.motion_vy <= 1.0f);
    }

    // lost_hold_ms==0, extreme source auto-aspect, uniform 4K/8K output scaling, deadzone==0,
    // OneEuroFilter sanitization/overflow, backwards timestamps, high-FPS & wide int64 spans
    {
        // lost_hold_ms == 0
        {
            AutoFrameConfig zcfg;
            zcfg.face_fill = 0.35f;
            zcfg.min_zoom = 1.0f;
            zcfg.max_zoom = 3.0f;
            zcfg.smooth_tau_sec = 0.05f;
            zcfg.deadzone = 0.0f;
            zcfg.lost_hold_ms = 0;
            AutoFramer zf(zcfg);

            FaceBox base_f{590.0f, 290.0f, 690.0f, 410.0f, 0.98f, false, {}};
            const auto z0 = zf.update({base_f}, 1280, 720, 1000);
            const auto z1 = zf.update({base_f}, 1280, 720, 1033);
            FaceBox spike_f{515.0f, 200.0f, 765.0f, 500.0f, 0.98f, false, {}};
            const auto z_spike = zf.update({spike_f}, 1280, 720, 1066);
            CHECK(z_spike.crop_px.h - z1.crop_px.h < 40.0f);

            const auto z_lost = zf.update({}, 1280, 720, 1100);
            CHECK(!z_lost.state.tracking && !z_lost.state.holding);

            auto z_re = zf.update({spike_f}, 1280, 720, 1133);
            for (int k = 1; k <= 25; ++k) {
                z_re = zf.update({spike_f}, 1280, 720, 1133 + k * 33);
            }
            CHECK(z_re.crop_px.h > 680.0f);
            (void)z0;
        }

        // Extreme source auto-aspect (100x1000 and 1280x100)
        {
            struct ExtremeCase {
                int w;
                int h;
            };
            for (const auto& ec : {ExtremeCase{100, 1000}, ExtremeCase{1280, 100}}) {
                for (bool en : {false, true}) {
                    AutoFrameConfig ecfg;
                    ecfg.enabled = en;
                    ecfg.target_aspect = 0.0f;
                    ecfg.min_zoom = 1.0f;
                    ecfg.max_zoom = 2.4f;
                    AutoFramer ef(ecfg);

                    const auto r_full = ef.update({}, ec.w, ec.h, 1000);
                    CHECK(std::abs(r_full.crop_px.w - static_cast<float>(ec.w)) < 1e-2f);
                    CHECK(std::abs(r_full.crop_px.h - static_cast<float>(ec.h)) < 1e-2f);
                    CHECK(std::abs(r_full.state.zoom - 1.0f) < 1e-3f);

                    FaceBox fb{ec.w * 0.3f, ec.h * 0.3f, ec.w * 0.7f, ec.h * 0.7f, 0.95f, false, {}};
                    const auto r_tr = ef.update({fb}, ec.w, ec.h, 1033);
                    CHECK(std::isfinite(r_tr.crop_px.x) && std::isfinite(r_tr.crop_px.y));
                    CHECK(std::isfinite(r_tr.crop_px.w) && std::isfinite(r_tr.crop_px.h));
                    CHECK(r_tr.crop_px.x >= 0.0f && r_tr.crop_px.y >= 0.0f);
                    CHECK(r_tr.crop_px.x + r_tr.crop_px.w <= static_cast<float>(ec.w) + 1e-2f);
                    CHECK(r_tr.crop_px.y + r_tr.crop_px.h <= static_cast<float>(ec.h) + 1e-2f);
                }
            }
        }

        // compute_output_dimensions() uniform scaling for portrait 4K & >4K sources
        {
            int w = 0, h = 0;
            compute_output_dimensions(2160, 3840, 0.0f, 0, 0, w, h);
            CHECK(w == 1214 && h == 2160);
            CHECK(std::abs((static_cast<float>(w) / static_cast<float>(h)) - (2160.0f / 3840.0f)) < 0.01f);

            compute_output_dimensions(4096, 3072, 0.0f, 0, 0, w, h);
            CHECK(w == 2880 && h == 2160);

            compute_output_dimensions(4096, 2160, 0.0f, 0, 0, w, h);
            CHECK(w == 3840 && h == 2024);

            compute_output_dimensions(7680, 4320, 16.0f / 9.0f, 0, 0, w, h);
            CHECK(w == 3840 && h == 2160);
        }

        // --frame-deadzone 0 disables BOTH pan and zoom deadzones
        {
            AutoFrameConfig dz0_cfg;
            dz0_cfg.face_fill = 0.35f;
            dz0_cfg.min_zoom = 1.0f;
            dz0_cfg.max_zoom = 2.5f;
            dz0_cfg.smooth_tau_sec = 0.12f;
            dz0_cfg.deadzone = 0.0f;

            AutoFrameConfig dz_def_cfg = dz0_cfg;
            dz_def_cfg.deadzone = 0.045f;

            AutoFramer f_dz0(dz0_cfg);
            AutoFramer f_def(dz_def_cfg);

            FaceBox f_init{590.0f, 250.0f, 690.0f, 390.0f, 0.98f, false, {}};
            const auto r0_dz0 = f_dz0.update({f_init}, 1280, 720, 1000);
            const auto r0_def = f_def.update({f_init}, 1280, 720, 1000);

            FaceBox f_grow{588.25f, 247.55f, 691.75f, 392.45f, 0.98f, false, {}};
            FramingResult r_dz0 = r0_dz0;
            FramingResult r_def = r0_def;
            for (int k = 1; k <= 40; ++k) {
                r_dz0 = f_dz0.update({f_grow}, 1280, 720, 1000 + k * 33);
                r_def = f_def.update({f_grow}, 1280, 720, 1000 + k * 33);
            }
            CHECK(r_dz0.crop_px.h > r0_dz0.crop_px.h + 8.0f);
            CHECK(std::abs(r_def.crop_px.h - r0_def.crop_px.h) < 1e-3f);
        }

        // OneEuroFilter parameter sanitization and derivative/cutoff overflow safety
        {
            for (const auto& params : std::vector<std::array<float, 3>>{
                     {kNaN, kNaN, kNaN},
                     {kInf, kInf, kInf},
                     {-1.0f, -2.0f, -1.0f},
                     {0.0f, 0.0f, 0.0f},
                 }) {
                OneEuroFilter sf(params[0], params[1], params[2]);
                const float y0 = sf.filter(0.2f, 0.033f);
                const float y1 = sf.filter(0.8f, 0.033f);
                CHECK(std::isfinite(y0) && std::abs(y0 - 0.2f) < 1e-6f);
                CHECK(std::isfinite(y1) && y1 > 0.2f && y1 <= 0.8f);
            }

            OneEuroFilter ovf(0.55f, 2.5f, 1.0f);
            CHECK(std::isfinite(ovf.filter(-1e38f, 0.033f)));
            const float v_jump = ovf.filter(1e38f, 0.001f);
            CHECK(std::isfinite(v_jump));
            const float v_rec = ovf.filter(0.5f, 0.033f);
            CHECK(std::isfinite(v_rec) && std::abs(v_rec - 0.5f) < 1e-3f);
            const float v_next = ovf.filter(0.6f, 0.033f);
            CHECK(std::isfinite(v_next) && v_next > 0.5f && v_next <= 0.6f);

            OneEuroFilter ovf_beta(0.55f, 1e4f, 1.0f);
            CHECK(std::isfinite(ovf_beta.filter(0.0f, 0.033f)));
            CHECK(std::isfinite(ovf_beta.filter(1e36f, 0.033f)));
            CHECK(std::isfinite(ovf_beta.filter(1.0f, 0.033f)));
        }

        // AutoFramer backwards timestamps never rewind state
        {
            AutoFrameConfig bcfg;
            bcfg.deadzone = 0.0f;
            bcfg.smooth_tau_sec = 0.15f;
            AutoFramer bf(bcfg);

            auto mk = [](float cx) {
                return FaceBox{cx - 60.0f, 260.0f, cx + 60.0f, 400.0f, 0.96f, false, {}};
            };
            bf.update({mk(400.0f)}, 1280, 720, 1000);
            FramingResult r_fwd{};
            for (int i = 1; i <= 5; ++i) {
                r_fwd = bf.update({mk(400.0f + i * 35.0f)}, 1280, 720, 1000 + i * 33);
            }
            CHECK(r_fwd.state.motion_vx > 0.20f);
            const float saved_x = r_fwd.crop_px.x;
            const float saved_vx = r_fwd.state.motion_vx;

            const auto r_back = bf.update({mk(100.0f)}, 1280, 720, 900);
            CHECK(std::abs(r_back.crop_px.x - saved_x) < 1e-4f);
            CHECK(std::abs(r_back.state.motion_vx - saved_vx) < 1e-4f);
            CHECK(r_back.state.timestamp_ms == r_fwd.state.timestamp_ms);

            const auto r_back_empty = bf.update({}, 1280, 720, 950);
            CHECK(std::abs(r_back_empty.crop_px.x - saved_x) < 1e-4f);
            CHECK(r_back_empty.state.holding);
            CHECK(r_back_empty.state.timestamp_ms == r_fwd.state.timestamp_ms);

            const auto r_next = bf.update({mk(610.0f)}, 1280, 720, 1198);
            CHECK(r_next.state.motion_vx > 0.20f);
            CHECK(r_next.crop_px.x >= saved_x);
            CHECK(r_next.state.timestamp_ms == 1198);
        }

        // FrameMotionMeter: duplicate-ts preserves prev_, high-FPS (>250 FPS), wide int64 spans
        {
            FrameMotionMeter meter;
            std::vector<uint8_t> dark(128 * 72 * 3, 20);
            std::vector<uint8_t> bright(128 * 72 * 3, 240);
            (void)meter.update(dark.data(), 128, 72, 1000);
            CHECK(meter.update(dark.data(), 128, 72, 1033).energy == 0.0f);
            CHECK(meter.update(bright.data(), 128, 72, 1033).energy == 0.0f);
            CHECK(meter.update(dark.data(), 128, 72, 1066).energy == 0.0f);

            meter.reset();
            FrameMotionSample hi{};
            for (int step = 0; step <= 20; ++step) {
                const auto frame = make_blob(128, 72, 8 + step * 4, 20, 24, 32);
                hi = meter.update(frame.data(), 128, 72, 2000 + step * 2);
            }
            CHECK(hi.energy > 0.1f);
            CHECK(hi.vx > 0.15f);

            meter.reset();
            const auto w0 = meter.update(dark.data(), 128, 72, kI64Min);
            const auto w1 = meter.update(bright.data(), 128, 72, kI64Max);
            const auto w2 = meter.update(dark.data(), 128, 72, kI64Min);
            const auto w3 = meter.update(bright.data(), 128, 72, kI64Max);
            for (const auto& ws : {w0, w1, w2, w3}) {
                CHECK(std::isfinite(ws.energy) && std::isfinite(ws.vx) && std::isfinite(ws.vy));
            }
        }

        // AutoFramer wide int64 spans & high-FPS sub-4ms motion accumulation
        {
            for (bool en : {true, false}) {
                AutoFrameConfig wcfg;
                wcfg.enabled = en;
                AutoFramer wf(wcfg);
                const auto r1 = wf.update({center_face}, 1280, 720, kI64Min);
                const auto r2 = wf.update({center_face}, 1280, 720, kI64Max);
                const auto r3 = wf.update({}, 1280, 720, kI64Min);
                const auto r4 = wf.update({}, 1280, 720, kI64Max);
                CHECK(r1.state.timestamp_ms == kI64Min);
                CHECK(r2.state.timestamp_ms == kI64Max);
                CHECK(r3.state.timestamp_ms == kI64Max);
                CHECK(r4.state.timestamp_ms == kI64Max);
                for (const auto& r : {r1, r2, r3, r4}) {
                    CHECK(std::isfinite(r.crop_px.x) && std::isfinite(r.crop_px.w));
                    CHECK(std::isfinite(r.state.motion_vx) && std::isfinite(r.state.motion_energy));
                }
            }

            OneEuroFilter rst_f;
            CHECK(std::abs(rst_f.filter(0.75f, 0.033f) - 0.75f) < 1e-6f);
            CHECK(rst_f.filter(0.95f, 0.033f) > 0.75f);
            rst_f.reset();
            CHECK(!rst_f.initialized());
            CHECK(rst_f.value() == 0.0f);

            auto mk = [](float cx) {
                return FaceBox{cx - 60.0f, 260.0f, cx + 60.0f, 400.0f, 0.96f, false, {}};
            };
            AutoFrameConfig hcfg;
            AutoFramer hf_fps(hcfg);
            FramingResult r_hi{};
            for (int step = 0; step <= 40; ++step) {
                r_hi = hf_fps.update({mk(300.0f + step * 8.0f)}, 1280, 720, 1000 + step * 2);
            }
            CHECK(r_hi.state.motion_vx > 0.25f);
            CHECK(r_hi.state.motion_energy > 0.30f);

            const float prev_vx = r_hi.state.motion_vx;
            const float prev_e = r_hi.state.motion_energy;
            const auto r_dup = hf_fps.update({mk(300.0f + 40 * 8.0f)}, 1280, 720, 1000 + 40 * 2);
            CHECK(std::abs(r_dup.state.motion_vx - prev_vx) < 1e-6f);
            CHECK(std::abs(r_dup.state.motion_energy - prev_e) < 1e-6f);

            AutoFramer r_back_framer(hcfg);
            r_back_framer.update({mk(200.0f)}, 1280, 720, 1000);
            r_back_framer.reset();
            const auto r_stale = r_back_framer.update({mk(1000.0f)}, 1280, 720, 990);
            CHECK(r_stale.state.motion_vx == 0.0f && r_stale.state.motion_energy == 0.0f);
            CHECK(r_stale.state.timestamp_ms == 1000);
            const auto r_fresh = r_back_framer.update({mk(1000.0f)}, 1280, 720, 1033);
            CHECK(r_fresh.state.motion_vx == 0.0f && r_fresh.state.motion_energy == 0.0f);
            CHECK(r_fresh.state.timestamp_ms == 1033);
        }
    }
}

void test_bilinear_crop_and_reset_clamps() {
    const FaceBox center_face = make_center_face();
    const float kNaN = std::numeric_limits<float>::quiet_NaN();

    // (a) crop_and_resize_rgb: bilinear midpoint, gradient, fractional crop, upscale/downscale, and 1x1
    {
        const uint8_t img2x2[2 * 2 * 3] = {
            0,   40,  100,
            200, 80,  100,
            0,   120, 200,
            200, 160, 200,
        };
        uint8_t mid1x1[3] = {0, 0, 0};
        crop_and_resize_rgb(img2x2, 2, 2, CropRect{0.0f, 0.0f, 2.0f, 2.0f}, mid1x1, 1, 1);
        CHECK(mid1x1[0] == 100 && mid1x1[1] == 100 && mid1x1[2] == 150);

        const uint8_t px1[3] = {42, 137, 219};
        uint8_t out1[3] = {0, 0, 0};
        crop_and_resize_rgb(px1, 1, 1, CropRect{0.0f, 0.0f, 1.0f, 1.0f}, out1, 1, 1);
        CHECK(out1[0] == 42 && out1[1] == 137 && out1[2] == 219);

        std::vector<uint8_t> out8x8(8 * 8 * 3, 0);
        crop_and_resize_rgb(px1, 1, 1, CropRect{0.0f, 0.0f, 1.0f, 1.0f}, out8x8.data(), 8, 8);
        for (int i = 0; i < 64; ++i) {
            CHECK(out8x8[i * 3 + 0] == 42 && out8x8[i * 3 + 1] == 137 && out8x8[i * 3 + 2] == 219);
        }

        std::vector<uint8_t> grad8(8 * 8 * 3, 0);
        for (int y = 0; y < 8; ++y) {
            for (int x = 0; x < 8; ++x) {
                uint8_t* p = &grad8[(y * 8 + x) * 3];
                p[0] = static_cast<uint8_t>(x * 32);
                p[1] = static_cast<uint8_t>(y * 32);
                p[2] = 180;
            }
        }
        uint8_t center1[3] = {0, 0, 0};
        crop_and_resize_rgb(grad8.data(), 8, 8, CropRect{0.0f, 0.0f, 8.0f, 8.0f}, center1, 1, 1);
        CHECK(std::abs(static_cast<int>(center1[0]) - 112) <= 1);
        CHECK(std::abs(static_cast<int>(center1[1]) - 112) <= 1);
        CHECK(center1[2] == 180);

        std::vector<uint8_t> ramp4(4 * 4 * 3, 0);
        for (int y = 0; y < 4; ++y) {
            for (int x = 0; x < 4; ++x) {
                uint8_t* p = &ramp4[(y * 4 + x) * 3];
                p[0] = static_cast<uint8_t>(x * 80);
                p[1] = static_cast<uint8_t>(y * 80);
                p[2] = 64;
            }
        }
        std::vector<uint8_t> frac_out(2 * 2 * 3, 0);
        crop_and_resize_rgb(ramp4.data(), 4, 4, CropRect{0.5f, 0.5f, 2.0f, 2.0f}, frac_out.data(), 2, 2);
        CHECK(std::abs(static_cast<int>(frac_out[0]) - 40) <= 1 &&
              std::abs(static_cast<int>(frac_out[1]) - 40) <= 1 && frac_out[2] == 64);
        CHECK(std::abs(static_cast<int>(frac_out[3]) - 120) <= 1 &&
              std::abs(static_cast<int>(frac_out[4]) - 40) <= 1);
        CHECK(std::abs(static_cast<int>(frac_out[6]) - 40) <= 1 &&
              std::abs(static_cast<int>(frac_out[7]) - 120) <= 1);
        CHECK(std::abs(static_cast<int>(frac_out[9]) - 120) <= 1 &&
              std::abs(static_cast<int>(frac_out[10]) - 120) <= 1);

        std::vector<uint8_t> up16(16 * 16 * 3, 0);
        crop_and_resize_rgb(ramp4.data(), 4, 4, CropRect{0.0f, 0.0f, 4.0f, 4.0f}, up16.data(), 16, 16);
        for (int y = 0; y < 16; ++y) {
            for (int x = 1; x < 16; ++x) {
                CHECK(up16[(y * 16 + x) * 3 + 0] >= up16[(y * 16 + (x - 1)) * 3 + 0]);
            }
        }
        for (int y = 1; y < 16; ++y) {
            for (int x = 0; x < 16; ++x) {
                CHECK(up16[(y * 16 + x) * 3 + 1] >= up16[((y - 1) * 16 + x) * 3 + 1]);
            }
        }
        CHECK(up16[0] == 0 && up16[(15 * 16 + 15) * 3 + 0] == 240);

        std::vector<uint8_t> down4(4 * 4 * 3, 0);
        crop_and_resize_rgb(up16.data(), 16, 16, CropRect{0.0f, 0.0f, 16.0f, 16.0f}, down4.data(), 4, 4);
        for (int y = 0; y < 4; ++y) {
            for (int x = 0; x < 4; ++x) {
                const uint8_t* orig = &ramp4[(y * 4 + x) * 3];
                const uint8_t* rt = &down4[(y * 4 + x) * 3];
                const int tol = (x == 0 || x == 3 || y == 0 || y == 3) ? 6 : 2;
                CHECK(std::abs(static_cast<int>(rt[0]) - static_cast<int>(orig[0])) <= tol);
                CHECK(std::abs(static_cast<int>(rt[1]) - static_cast<int>(orig[1])) <= tol);
                CHECK(rt[2] == 64);
            }
        }

        std::vector<uint8_t> grad16(16 * 16 * 3, 0);
        for (int y = 0; y < 16; ++y) {
            for (int x = 0; x < 16; ++x) {
                uint8_t* p = &grad16[(y * 16 + x) * 3];
                p[0] = static_cast<uint8_t>(x * 16);
                p[1] = static_cast<uint8_t>(y * 16);
                p[2] = 99;
            }
        }
        crop_and_resize_rgb(grad16.data(), 16, 16, CropRect{0.0f, 0.0f, 16.0f, 16.0f}, down4.data(), 4, 4);
        for (int y = 0; y < 4; ++y) {
            for (int x = 0; x < 4; ++x) {
                const int exp_r = 64 * x + 24;
                const int exp_g = 64 * y + 24;
                const uint8_t* p = &down4[(y * 4 + x) * 3];
                CHECK(std::abs(static_cast<int>(p[0]) - exp_r) <= 1);
                CHECK(std::abs(static_cast<int>(p[1]) - exp_g) <= 1);
                CHECK(p[2] == 99);
            }
        }
    }

    // The fast paths of crop_and_resize_rgb give exactly the bytes of the plain bilinear formula
    {
        constexpr int kSw = 37, kSh = 23;
        std::vector<uint8_t> src(kSw * kSh * 3); // exact size, so that ASan sees any read past the end
        for (size_t i = 0; i < src.size(); ++i) src[i] = i % 5 == 0 ? 255 : static_cast<uint8_t>(i * 73 + i / 111 * 29);
        const auto tap = [](float start, float size, int out, int out_size, int in_size) {
            const float at = std::clamp(start + (static_cast<float>(out) + 0.5f) * (size / static_cast<float>(out_size)) - 0.5f, 0.0f,
                                        static_cast<float>(in_size - 1));
            const int a = static_cast<int>(at);
            return std::array<int, 3>{a, std::min(a + 1, in_size - 1), static_cast<int>((at - static_cast<float>(a)) * 256.0f + 0.5f)};
        };
        for (const CropRect& crop : {CropRect{0.0f, 0.0f, 37.0f, 23.0f}, CropRect{7.3f, 2.6f, 29.7f, 20.4f}, CropRect{3.0f, 4.0f, 5.5f, 3.1f}}) {
            for (const auto& [dw, dh] : {std::pair{37, 22}, {24, 15}, {90, 61}, {6, 5}, {1, 1}}) {
                std::vector<uint8_t> out(static_cast<size_t>(dw * dh * 3));
                crop_and_resize_rgb(src.data(), kSw, kSh, crop, out.data(), dw, dh);
                for (int i = 0; i < dw * dh * 3; ++i) {
                    const auto [x0, x1, fx] = tap(crop.x, crop.w, i / 3 % dw, dw, kSw);
                    const auto [y0, y1, fy] = tap(crop.y, crop.h, i / 3 / dw, dh, kSh);
                    const auto at = [&, c = i % 3](int x, int y) { return int{src[static_cast<size_t>((y * kSw + x) * 3 + c)]}; };
                    const int top = at(x0, y0) * (256 - fx) + at(x1, y0) * fx, bottom = at(x0, y1) * (256 - fx) + at(x1, y1) * fx;
                    CHECK(out[static_cast<size_t>(i)] == (top * (256 - fy) + bottom * fy + 32768) >> 16);
                }
            }
        }
    }

    // (b) AutoFramer::reset() deadzone unlock & immediate no-face zoom-out
    {
        AutoFrameConfig rcfg;
        rcfg.face_fill = 0.35f;
        rcfg.min_zoom = 1.0f;
        rcfg.max_zoom = 2.5f;
        rcfg.smooth_tau_sec = 0.20f;
        rcfg.deadzone = 0.08f;
        rcfg.lost_hold_ms = 5000;
        AutoFramer rf(rcfg);

        FaceBox base_f{590.0f, 250.0f, 690.0f, 390.0f, 0.98f, false, {}};
        const auto r_init = rf.update({base_f}, 1280, 720, 1000);
        CHECK(r_init.state.zoom > 1.6f);

        FaceBox slight_shift = base_f;
        slight_shift.x1 += 20.0f;
        slight_shift.x2 += 20.0f;
        FramingResult r_locked = r_init;
        int64_t t = 1000;
        for (int k = 1; k <= 10; ++k) {
            t += 33;
            r_locked = rf.update({slight_shift}, 1280, 720, t);
        }
        CHECK(std::abs(r_locked.crop_px.x - r_init.crop_px.x) < 1e-4f);

        rf.reset();
        FramingResult r_unlocked = r_locked;
        for (int k = 1; k <= 40; ++k) {
            t += 33;
            r_unlocked = rf.update({slight_shift}, 1280, 720, t);
        }
        CHECK(r_unlocked.crop_px.x > r_init.crop_px.x + 12.0f);

        rf.reset();
        t += 33;
        const auto r_nf0 = rf.update({}, 1280, 720, t);
        CHECK(!r_nf0.state.tracking && !r_nf0.state.holding);
        FramingResult r_nf = r_nf0;
        for (int k = 1; k <= 120; ++k) {
            t += 33;
            r_nf = rf.update({}, 1280, 720, t);
        }
        CHECK(!r_nf.state.holding);
        CHECK(r_nf.state.zoom < 1.01f);
        CHECK(r_nf.crop_px.w > 1270.0f);
    }

    // (c) AutoFramer constructor clamps (low, high, inverted zoom, NaN defaults)
    {
        AutoFrameConfig lo;
        lo.target_aspect = -3.0f;
        lo.face_fill = 0.01f;
        lo.headroom = 0.01f;
        lo.min_zoom = 0.1f;
        lo.max_zoom = 0.2f;
        lo.smooth_tau_sec = 0.0f;
        lo.deadzone = -0.5f;
        lo.lost_hold_ms = -100;
        AutoFramer f_lo(lo);
        CHECK(f_lo.config().target_aspect == 0.0f);
        CHECK(std::abs(f_lo.config().face_fill - 0.12f) < 1e-6f);
        CHECK(std::abs(f_lo.config().headroom - 0.18f) < 1e-6f);
        CHECK(std::abs(f_lo.config().min_zoom - 1.0f) < 1e-6f);
        CHECK(std::abs(f_lo.config().max_zoom - 1.0f) < 1e-6f);
        CHECK(std::abs(f_lo.config().smooth_tau_sec - 0.05f) < 1e-6f);
        CHECK(f_lo.config().deadzone == 0.0f);
        CHECK(f_lo.config().lost_hold_ms == 0);

        AutoFrameConfig hi;
        hi.target_aspect = 12.0f;
        hi.face_fill = 2.0f;
        hi.headroom = 2.0f;
        hi.min_zoom = 9.0f;
        hi.max_zoom = 9.0f;
        hi.smooth_tau_sec = 9.0f;
        hi.deadzone = 1.5f;
        hi.lost_hold_ms = 9999999;
        AutoFramer f_hi(hi);
        CHECK(std::abs(f_hi.config().target_aspect - 5.0f) < 1e-6f);
        CHECK(std::abs(f_hi.config().face_fill - 0.85f) < 1e-6f);
        CHECK(std::abs(f_hi.config().headroom - 0.65f) < 1e-6f);
        CHECK(std::abs(f_hi.config().min_zoom - 6.0f) < 1e-6f);
        CHECK(std::abs(f_hi.config().max_zoom - 6.0f) < 1e-6f);
        CHECK(std::abs(f_hi.config().smooth_tau_sec - 3.0f) < 1e-6f);
        CHECK(std::abs(f_hi.config().deadzone - 0.35f) < 1e-6f);
        CHECK(f_hi.config().lost_hold_ms == 600000);

        AutoFrameConfig inv_z;
        inv_z.target_aspect = 0.05f;
        inv_z.min_zoom = 3.5f;
        inv_z.max_zoom = 2.0f;
        AutoFramer f_inv(inv_z);
        CHECK(std::abs(f_inv.config().target_aspect - 0.2f) < 1e-6f);
        CHECK(std::abs(f_inv.config().min_zoom - 3.5f) < 1e-6f);
        CHECK(std::abs(f_inv.config().max_zoom - 3.5f) < 1e-6f);

        AutoFrameConfig nan_c;
        nan_c.target_aspect = kNaN;
        nan_c.face_fill = kNaN;
        nan_c.headroom = kNaN;
        nan_c.min_zoom = kNaN;
        nan_c.max_zoom = kNaN;
        nan_c.smooth_tau_sec = kNaN;
        nan_c.deadzone = kNaN;
        AutoFramer f_nan(nan_c);
        CHECK(f_nan.config().target_aspect == 0.0f);
        CHECK(std::abs(f_nan.config().face_fill - 0.34f) < 1e-6f);
        CHECK(std::abs(f_nan.config().headroom - 0.42f) < 1e-6f);
        CHECK(std::abs(f_nan.config().min_zoom - 1.0f) < 1e-6f);
        CHECK(std::abs(f_nan.config().max_zoom - 2.4f) < 1e-6f);
        CHECK(std::abs(f_nan.config().smooth_tau_sec - 0.45f) < 1e-6f);
        CHECK(std::abs(f_nan.config().deadzone - 0.045f) < 1e-6f);
    }

    // (d) Huge finite FaceBox (+/-1e38f) and huge finite landmarks stay finite & bounded
    {
        AutoFramer huge_f;
        FaceBox huge_span{-1e38f, -1e38f, 1e38f, 1e38f, 0.99f, false, {}};
        const auto r_span = huge_f.update({huge_span}, 1280, 720, 1000);
        CHECK(r_span.tracked_face_index == -1);
        CHECK(std::isfinite(r_span.crop_px.x) && std::isfinite(r_span.crop_px.y));
        CHECK(std::isfinite(r_span.crop_px.w) && std::isfinite(r_span.crop_px.h));
        CHECK(std::isfinite(r_span.state.zoom) && std::isfinite(r_span.state.motion_energy));

        FaceBox huge_lm{-1e38f, -1e38f, 1e38f, 1e38f, 0.99f, true,
                        {{{1e38f, -1e38f}, {-1e38f, 1e38f}, {1e38f, 1e38f}, {-1e38f, -1e38f}, {0.0f, 0.0f}}}};
        const auto r_mix = huge_f.update({huge_lm, center_face}, 1280, 720, 1033);
        CHECK(r_mix.tracked_face_index == 1);
        CHECK(std::isfinite(r_mix.crop_px.x) && std::isfinite(r_mix.crop_px.w));

        FaceBox large_fin{1e18f, 1e18f, 1.0001e18f, 1.0001e18f, 0.95f, false, {}};
        const auto r_fin = huge_f.update({large_fin}, 1280, 720, 1066);
        CHECK(std::isfinite(r_fin.crop_px.x) && std::isfinite(r_fin.crop_px.y));
        CHECK(std::isfinite(r_fin.crop_px.w) && std::isfinite(r_fin.crop_px.h));
        CHECK(r_fin.crop_px.x >= 0.0f && r_fin.crop_px.y >= 0.0f);
        CHECK(r_fin.crop_px.x + r_fin.crop_px.w <= 1280.01f);
        CHECK(r_fin.crop_px.y + r_fin.crop_px.h <= 720.01f);
        CHECK(std::isfinite(r_fin.state.face_rel.x) && r_fin.state.face_rel.x >= 0.0f && r_fin.state.face_rel.x <= 1.0f);
        CHECK(std::isfinite(r_fin.state.motion_vx) && std::isfinite(r_fin.state.motion_vy));
        CHECK(std::isfinite(r_fin.state.motion_energy));
    }
}

void test_numerical_stability_and_overflow_safety() {
    // (a) Non-terminating aspect ratios (1600x720, 1920x900, 800x720, 1366x768, 2560x1080) under
    //     --no-auto-frame and auto-frame: non-negative crop_px.x/y (no -0.0), state.w/h <= 1.0, no "-0.0000"
    const std::pair<int, int> tricky_dims[] = {
        {1600, 720},
        {1920, 900},
        {800, 720},
        {1366, 768},
        {2560, 1080},
    };
    for (const auto& [w, h] : tricky_dims) {
        const float sw = static_cast<float>(w);
        const float sh = static_cast<float>(h);
        const float exact_ar = sw / sh;
        for (bool enabled : {false, true}) {
            for (float aspect : {0.0f, exact_ar, 16.0f / 9.0f, 1.0f, 9.0f / 16.0f}) {
                AutoFrameConfig c;
                c.enabled = enabled;
                c.target_aspect = aspect;
                AutoFramer f(c);
                FaceBox fb{sw * 0.4f, sh * 0.3f, sw * 0.6f, sh * 0.7f, 0.95f, false, {}};
                const auto r = f.update({fb}, w, h, 1000);
                CHECK(std::isfinite(r.crop_px.x) && r.crop_px.x >= 0.0f && !std::signbit(r.crop_px.x));
                CHECK(std::isfinite(r.crop_px.y) && r.crop_px.y >= 0.0f && !std::signbit(r.crop_px.y));
                CHECK(std::isfinite(r.crop_px.w) && r.crop_px.w <= sw);
                CHECK(std::isfinite(r.crop_px.h) && r.crop_px.h <= sh);
                CHECK(r.crop_px.x + r.crop_px.w <= sw + 1e-3f);
                CHECK(r.crop_px.y + r.crop_px.h <= sh + 1e-3f);
                CHECK(r.state.x >= 0.0f && !std::signbit(r.state.x));
                CHECK(r.state.y >= 0.0f && !std::signbit(r.state.y));
                CHECK(r.state.w <= 1.0f && r.state.h <= 1.0f);
                const std::string json = framing_state_to_json(r.state);
                CHECK(json.find("-0.0000") == std::string::npos);
                CHECK(json.find("nan") == std::string::npos && json.find("inf") == std::string::npos);
            }
        }
    }

    // (b) Large finite 2e38f / 3e38f FaceBox overflow safety (positive & negative, with/without landmarks)
    {
        AutoFrameConfig c;
        c.target_aspect = 0.2f;
        AutoFramer f(c);

        const FaceBox huge_cases[] = {
            FaceBox{0.0f, 100.0f, 3.0e38f, 101.0f, 0.95f, false, {}},
            FaceBox{2.0e38f, 2.0e38f, 3.0e38f, 3.0e38f, 0.95f, false, {}},
            FaceBox{-3.0e38f, -3.0e38f, -2.0e38f, -2.0e38f, 0.95f, false, {}},
            FaceBox{2.0e38f, 2.0e38f, 2.0e38f + 1.0e32f, 2.0e38f + 1.0e32f, 0.95f, true,
                    {{{2.1e38f, 2.1e38f}, {2.2e38f, 2.1e38f}, {2.15e38f, 2.15e38f},
                      {2.1e38f, 2.2e38f}, {2.2e38f, 2.2e38f}}}},
        };
        int64_t ts = 1000;
        for (const auto& fb : huge_cases) {
            const auto r = f.update({fb}, 1280, 720, ts);
            ts += 33;
            CHECK(std::isfinite(r.crop_px.x) && r.crop_px.x >= 0.0f);
            CHECK(std::isfinite(r.crop_px.y) && r.crop_px.y >= 0.0f);
            CHECK(std::isfinite(r.crop_px.w) && r.crop_px.w > 0.0f && r.crop_px.w <= 1280.0f);
            CHECK(std::isfinite(r.crop_px.h) && r.crop_px.h > 0.0f && r.crop_px.h <= 720.0f);
            CHECK(std::isfinite(r.state.face.x) && std::isfinite(r.state.face.y));
            CHECK(std::isfinite(r.state.face.w) && std::isfinite(r.state.face.h));
            CHECK(std::isfinite(r.state.face_rel.x) && std::isfinite(r.state.face_rel.y));
            CHECK(std::isfinite(r.state.zoom) && r.state.zoom >= 1.0f);
            const std::string js = framing_state_to_json(r.state);
            CHECK(js.find("nan") == std::string::npos && js.find("inf") == std::string::npos);
        }
    }

    // (c) crop_and_resize_rgb thread_local BilinearTapX buffer across repeated & changing dst_w
    {
        const int src_w = 64;
        const int src_h = 36;
        std::vector<uint8_t> src(static_cast<size_t>(src_w) * static_cast<size_t>(src_h) * 3);
        for (int y = 0; y < src_h; ++y) {
            for (int x = 0; x < src_w; ++x) {
                const size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(src_w) + static_cast<size_t>(x)) * 3;
                src[idx + 0] = static_cast<uint8_t>(x * 4);
                src[idx + 1] = static_cast<uint8_t>(y * 7);
                src[idx + 2] = 128;
            }
        }
        const int widths[] = {32, 96, 96, 48, 128, 32};
        for (int dw : widths) {
            const int dh = 24;
            std::vector<uint8_t> dst(static_cast<size_t>(dw) * static_cast<size_t>(dh) * 3, 0);
            CropRect crop{8.0f, 4.0f, 48.0f, 28.0f};
            crop_and_resize_rgb(src.data(), src_w, src_h, crop, dst.data(), dw, dh);
            CHECK(dst[0] < dst[(static_cast<size_t>(dw) - 1) * 3]);
            for (int ox = 0; ox < dw; ++ox) {
                CHECK(dst[static_cast<size_t>(ox) * 3 + 2] == 128);
            }
        }
    }
}

// The row cache must not change a single output byte versus blending four pixels directly.
void test_resize_matches_reference() {
    constexpr int kW = 97, kH = 61;
    std::vector<uint8_t> src(static_cast<size_t>(kW * kH * 3));
    uint32_t seed = 1;
    for (uint8_t& v : src) {
        seed = seed * 1664525u + 1013904223u;
        v = static_cast<uint8_t>(seed >> 24);
    }
    const CropRect crops[] = {{0, 0, kW, kH}, {10.3f, 7.7f, 41.9f, 26.2f}, {60.5f, 40.25f, 36.5f, 20.75f}, {3, 5, 1, 1}};
    const int sizes[][2] = {{97, 61}, {200, 130}, {40, 22}, {7, 90}, {1, 1}};
    for (const CropRect& crop : crops) {
        for (const auto& [dw, dh] : sizes) {
            std::vector<uint8_t> out(static_cast<size_t>(dw * dh * 3));
            crop_and_resize_rgb(src.data(), kW, kH, crop, out.data(), dw, dh);
            const auto tap = [](float origin, float scale, int i, int n) {
                const float s = std::clamp(origin + (static_cast<float>(i) + 0.5f) * scale - 0.5f, 0.0f, static_cast<float>(n - 1));
                const int lo = static_cast<int>(s);
                return std::array<int, 3>{lo, std::min(lo + 1, n - 1), static_cast<int>((s - static_cast<float>(lo)) * 256.0f + 0.5f)};
            };
            for (int y = 0; y < dh; ++y) {
                const auto [y0, y1, fy] = tap(crop.y, crop.h / static_cast<float>(dh), y, kH);
                for (int x = 0; x < dw; ++x) {
                    const auto [x0, x1, fx] = tap(crop.x, crop.w / static_cast<float>(dw), x, kW);
                    for (int c = 0; c < 3; ++c) {
                        const auto px = [&](int sx, int sy) { return int{src[static_cast<size_t>((sy * kW + sx) * 3 + c)]}; };
                        const int want = (px(x0, y0) * (256 - fx) * (256 - fy) + px(x1, y0) * fx * (256 - fy) +
                                          px(x0, y1) * (256 - fx) * fy + px(x1, y1) * fx * fy + 32768) >> 16;
                        CHECK(out[static_cast<size_t>((y * dw + x) * 3 + c)] == want);
                    }
                }
            }
        }
    }
}

// The person must not smear into the blurred background, on either side, when the mask is coarser than the blur.
void test_blur_leaves_out_the_person_on_both_sides() {
    constexpr int kW = 320, kH = 48, kMaskW = 32;
    PersonMask mask{kMaskW, 1, std::vector<uint8_t>(kMaskW, 0)};
    std::fill(mask.data.begin() + 9, mask.data.begin() + 23, uint8_t{255});
    std::vector<uint8_t> src(static_cast<size_t>(kW * kH * 3)), dst(src.size());
    for (size_t i = 0; i < src.size(); ++i) src[i] = mask.data[i / 3 % kW / (kW / kMaskW)] != 0 ? 0 : 200;
    BackgroundStyle style;
    style.kind = BackgroundKind::Blur;
    BackgroundPainter(style).paint(src.data(), kW, kH, mask, dst.data());
    for (size_t i = 0; i < dst.size(); ++i) {
        const size_t x = i / 3 % kW;
        if (x < 85 || x >= 235) CHECK(dst[i] >= 198);
    }
}

// A pixel depends only on its neighbours, so cutting off the first column and row must not change the rest.
// This catches mistakes where one block of pixels ends and the next begins.
void test_sharpen_does_not_depend_on_position() {
    constexpr size_t kW = 200, kH = 9;
    std::vector<uint8_t> src(kW * kH * 3), cut;
    for (size_t i = 0; i < src.size(); ++i) src[i] = static_cast<uint8_t>((i * 37 + i / 600 * 91) ^ (i >> 5));
    for (size_t i = kW * 3; i < src.size(); ++i) {
        if (i % (kW * 3) >= 3) cut.push_back(src[i]);
    }
    std::vector<uint8_t> whole(src.size()), part(cut.size());
    sharpen_rgb(src.data(), kW, kH, 0.8f, whole.data());
    sharpen_rgb(cut.data(), kW - 1, kH - 1, 0.8f, part.data());
    CHECK(whole != src);
    for (size_t y = 1; y < kH - 1; ++y) {
        for (size_t i = 3; i < (kW - 1) * 3; ++i) CHECK(part[y * (kW - 1) * 3 + i] == whole[((y + 1) * kW + 1) * 3 + i]);
    }
}

void test_capture_health_state_machine() {
    static_assert(CaptureHealth::kGrabStallSettleMs == 350);
    static_assert(CaptureHealth::kLogErrorThreshold == 4);

    // (a) Slow-timeout escalation: no log for errors 1..3, log at #4, 5s log rate limit, reopen at #10
    {
        CaptureHealth h;
        CHECK(!h.needs_reopen());
        for (int i = 1; i <= 3; ++i) {
            const auto d = h.classify_grab_failure(0, 50, false);
            CHECK(d.action == GrabFailureAction::Retry);
            CHECK(d.backoff_ms == 0);
            CHECK(!d.should_log);
            CHECK(!d.should_settle);
            CHECK(!h.needs_reopen());
            CHECK(h.consecutive_errors() == i);
            CHECK(h.consecutive_fast_errors() == 0);
        }
        const auto d4 = h.classify_grab_failure(0, CaptureHealth::kFastFailThresholdMs, false);
        CHECK(d4.action == GrabFailureAction::Retry && d4.backoff_ms == 0 && d4.should_log && d4.should_settle);
        CHECK(!h.classify_grab_failure(4999, 50, false).should_log);
        CHECK(h.classify_grab_failure(5000, 50, false).should_log);
        for (int i = 7; i <= 9; ++i) {
            const auto d = h.classify_grab_failure(5100 + i, 20, false);
            CHECK(d.action == GrabFailureAction::Retry && d.backoff_ms == 0 && d.should_settle && !h.needs_reopen());
        }
        const auto d10 = h.classify_grab_failure(10000, 20, false);
        CHECK(d10.action == GrabFailureAction::Reopen && d10.backoff_ms == 0 && d10.should_log && d10.should_settle);
        CHECK(h.needs_reopen());

        // Explicit GrabFailureDecision::should_settle boundaries on fresh instances:
        // elapsed_ms 349 vs 350 on error #1, consecutive_errors 3 vs 4 with short elapsed_ms, and Reopen
        CaptureHealth stall_349;
        const auto d349 = stall_349.classify_grab_failure(100, 349, false);
        CHECK(d349.action == GrabFailureAction::Retry && !d349.should_settle && stall_349.consecutive_errors() == 1);

        CaptureHealth stall_350;
        const auto d350 = stall_350.classify_grab_failure(100, 350, false);
        CHECK(d350.action == GrabFailureAction::Retry && d350.should_settle && stall_350.consecutive_errors() == 1);

        CaptureHealth err_count;
        for (int i = 1; i <= 3; ++i) {
            const auto de = err_count.classify_grab_failure(100 + i * 20, 20, false);
            CHECK(de.action == GrabFailureAction::Retry && !de.should_settle && err_count.consecutive_errors() == i);
        }
        const auto de4 = err_count.classify_grab_failure(200, 20, false);
        CHECK(de4.action == GrabFailureAction::Retry && de4.should_settle && err_count.consecutive_errors() == 4);
    }

    // (b) Fast-fail backoff (< 5ms): 25ms..225ms ramp, reset fast streak on slow error, reopen at #10
    {
        CaptureHealth fast;
        for (int i = 1; i <= 3; ++i) {
            const auto d = fast.classify_grab_failure(1000 + i, i == 1 ? -1 : 4, false);
            CHECK(d.action == GrabFailureAction::Retry);
            CHECK(d.backoff_ms == 25 * i);
            CHECK(d.should_log == (i == 1));
            CHECK(!d.should_settle);
            CHECK(fast.consecutive_fast_errors() == i);
        }
        const auto slow_break = fast.classify_grab_failure(1100, 5, false);
        CHECK(slow_break.action == GrabFailureAction::Retry && slow_break.backoff_ms == 0 && slow_break.should_settle);
        CHECK(fast.consecutive_errors() == 4 && fast.consecutive_fast_errors() == 0);
        for (int i = 5; i <= 9; ++i) {
            const auto d = fast.classify_grab_failure(1200 + i, 0, false);
            CHECK(d.action == GrabFailureAction::Retry);
            CHECK(d.backoff_ms == 25 * (i - 4));
            CHECK(d.should_settle);
            CHECK(!fast.needs_reopen());
        }
        const auto d10 = fast.classify_grab_failure(1300, 0, false);
        CHECK(d10.action == GrabFailureAction::Reopen && d10.should_settle && fast.needs_reopen());
    }

    // (c) Immediate disconnect + reopen backoff (250/500/750/1000ms) + attempt budget exhaustion
    {
        CaptureHealth disc;
        const auto dd = disc.classify_grab_failure(100, 0, true);
        CHECK(dd.action == GrabFailureAction::Reopen && dd.should_log && dd.should_settle && disc.needs_reopen());

        const int64_t expected_backoffs[5] = {250, 500, 750, 1000, 1000};
        for (int attempt = 0; attempt < CaptureHealth::kMaxReopenAttempts; ++attempt) {
            const auto plan = disc.plan_reopen(100 + attempt * 100);
            CHECK(plan.action == ReopenAction::Reopen);
            CHECK(plan.backoff_ms == expected_backoffs[std::min(attempt, 4)]);
            CHECK(!disc.record_reopen_failure(150 + attempt * 100));
            CHECK(disc.needs_reopen() && disc.reopen_attempts() == attempt + 1);
        }
        const auto exhausted = disc.plan_reopen(2000);
        CHECK(exhausted.action == ReopenAction::FatalExit && exhausted.backoff_ms == 0);
    }

    // (d) 30s fatal window triggers FatalExit even with attempts left (including now_ms == 0 start)
    {
        CaptureHealth windowed;
        CHECK(windowed.plan_reopen(0).action == ReopenAction::Reopen);
        CHECK(windowed.record_reopen_failure(0));
        const auto before_limit = windowed.plan_reopen(29999);
        CHECK(before_limit.action == ReopenAction::Reopen && before_limit.backoff_ms == 500);
        const auto at_limit = windowed.plan_reopen(30000);
        CHECK(at_limit.action == ReopenAction::FatalExit && at_limit.backoff_ms == 0);
    }

    // (d2) An unplugged camera, where every open fails at once, is retried for the whole window
    {
        CaptureHealth unplugged;
        int64_t t = 0;
        unplugged.classify_grab_failure(t, 0, true);
        for (auto plan = unplugged.plan_reopen(t); plan.action == ReopenAction::Reopen; plan = unplugged.plan_reopen(t)) {
            t += plan.backoff_ms;
            unplugged.record_reopen_failure(t);
        }
        CHECK(t >= CaptureHealth::kMaxFatalWindowMs && t < CaptureHealth::kMaxFatalWindowMs + 1000);
    }

    // (e) Reopen-then-fail bounding keeps reopen_attempts & 30s window until record_success()
    {
        CaptureHealth flap;
        for (int attempt = 0; attempt < CaptureHealth::kMaxReopenAttempts; ++attempt) {
            CHECK(flap.classify_grab_failure(1000 + attempt * 10, 0, true).action ==
                  GrabFailureAction::Reopen);
            CHECK(flap.plan_reopen(1000 + attempt * 10).action == ReopenAction::Reopen);
            flap.record_reopen_success();
            CHECK(!flap.needs_reopen());
            CHECK(flap.consecutive_errors() == 0 && flap.consecutive_fast_errors() == 0);
            CHECK(flap.reopen_attempts() == attempt + 1);
        }
        CHECK(flap.classify_grab_failure(2000, 0, true).action == GrabFailureAction::Reopen);
        CHECK(flap.plan_reopen(2000).action == ReopenAction::FatalExit);

        flap.record_success();
        CHECK(!flap.needs_reopen() && flap.consecutive_errors() == 0 &&
              flap.consecutive_fast_errors() == 0 && flap.reopen_attempts() == 0);
        const auto fresh = flap.plan_reopen(2500);
        CHECK(fresh.action == ReopenAction::Reopen && fresh.backoff_ms == 250);
        CHECK(!flap.should_log(2500));
        CHECK(flap.should_log(6000));
    }

    // (f) Backwards / extreme int64 timestamps do not overflow or trip fatal window prematurely
    {
        CaptureHealth extreme;
        CHECK(extreme.plan_reopen(std::numeric_limits<int64_t>::max() - 10).action == ReopenAction::Reopen);
        CHECK(extreme.plan_reopen(std::numeric_limits<int64_t>::min()).action == ReopenAction::Reopen);
        CHECK(extreme.should_log(std::numeric_limits<int64_t>::max() - 10));
        CHECK(!extreme.should_log(std::numeric_limits<int64_t>::min()));
    }
}

void test_post_reset_blink_clamping_motion_and_blending() {
    // (a) Post-reset single-frame blink honors lost_hold_ms without resetting 1-Euro filters,
    //     while an immediate post-reset empty frame (no re-acquisition) still skips holding
    {
        AutoFrameConfig cfg;
        cfg.face_fill = 0.35f;
        cfg.min_zoom = 1.0f;
        cfg.max_zoom = 3.0f;
        cfg.smooth_tau_sec = 0.25f;
        cfg.deadzone = 0.05f;
        cfg.lost_hold_ms = 1000;
        AutoFramer framer(cfg);

        FaceBox left_f{180.0f, 250.0f, 280.0f, 390.0f, 0.98f, false, {}};
        FaceBox right_f{920.0f, 250.0f, 1020.0f, 390.0f, 0.98f, false, {}};
        FaceBox right_spike{820.0f, 140.0f, 1120.0f, 500.0f, 0.98f, false, {}}; // huge single-frame scale spike

        framer.update({left_f}, 1280, 720, 1000);
        framer.reset();

        // Immediate empty frame after reset() skips holding (has_last_face_ == false)
        const auto r_empty_after_reset = framer.update({}, 1280, 720, 1033);
        CHECK(!r_empty_after_reset.state.tracking && !r_empty_after_reset.state.holding);

        // Reset again, re-acquire face on far right (gimbal still slewing, force_recenter_ active)
        framer.reset();
        const auto r_acq = framer.update({right_f}, 1280, 720, 2000);
        CHECK(r_acq.state.tracking && !r_acq.state.holding);

        // Single-frame empty blink within lost_hold_ms MUST honor holding == true
        const auto r_blink = framer.update({}, 1280, 720, 2033);
        CHECK(!r_blink.state.tracking && r_blink.state.holding);

        // Backwards-timestamp empty blink while post-reset holding also keeps holding == true
        const auto r_blink_back = framer.update({}, 1280, 720, 2010);
        CHECK(!r_blink_back.state.tracking && r_blink_back.state.holding);

        // Compare resuming with a 2x scale spike after blink vs a fresh framer whose 1-Euro filter was reset:
        // because the blink did NOT set face_lost_expired_, the +/-18% outlier clamp stays active!
        AutoFramer fresh_framer(cfg);
        fresh_framer.update({left_f}, 1280, 720, 1000);
        fresh_framer.reset();
        fresh_framer.update({right_f}, 1280, 720, 2000);
        // Expire hold on fresh_framer so its 1-Euro filter WILL reset on re-acquisition
        fresh_framer.update({}, 1280, 720, 3500);
        const auto r_after_blink = framer.update({right_spike}, 1280, 720, 2066);
        const auto r_after_expire = fresh_framer.update({right_spike}, 1280, 720, 3533);
        CHECK(r_after_blink.state.tracking);
        CHECK(r_after_blink.crop_px.h < r_after_expire.crop_px.h);
    }

    // (b) state.face.{x,y,w,h} strictly clamped to [0, 1] for off-frame and extreme boxes
    {
        for (bool enabled : {true, false}) {
            AutoFrameConfig cfg;
            cfg.enabled = enabled;
            AutoFramer framer(cfg);

            const FaceBox off_left_top{-300.0f, -200.0f, -50.0f, -20.0f, 0.95f, false, {}};
            const auto r_lt = framer.update({off_left_top}, 1280, 720, 1000);
            CHECK(r_lt.state.face.valid);
            CHECK(r_lt.state.face.x == 0.0f && r_lt.state.face.y == 0.0f);
            CHECK(r_lt.state.face.w >= 0.0f && r_lt.state.face.w <= 1.0f);
            CHECK(r_lt.state.face.h >= 0.0f && r_lt.state.face.h <= 1.0f);

            const FaceBox off_right_bot{1200.0f, 700.0f, 3000.0f, 2000.0f, 0.95f, false, {}};
            const auto r_rb = framer.update({off_right_bot}, 1280, 720, 1033);
            CHECK(r_rb.state.face.valid);
            CHECK(r_rb.state.face.x == 1.0f && r_rb.state.face.y == 1.0f);
            CHECK(r_rb.state.face.w == 1.0f && r_rb.state.face.h == 1.0f);

            // Large finite boxes accepted by select_face() still clamp state.face.{x,y,w,h} to [0, 1]
            const FaceBox huge_pos{1.0e18f, 1.0e18f, 1.0001e18f, 1.0001e18f, 0.95f, false, {}};
            const auto r_hp = framer.update({huge_pos}, 1280, 720, 1066);
            CHECK(r_hp.state.face.valid);
            CHECK(r_hp.state.face.x == 1.0f && r_hp.state.face.y == 1.0f);
            CHECK(r_hp.state.face.w == 1.0f && r_hp.state.face.h == 1.0f);

            const FaceBox huge_neg{-1.0001e18f, -1.0001e18f, -1.0e18f, -1.0e18f, 0.95f, false, {}};
            const auto r_hn = framer.update({huge_neg}, 1280, 720, 1100);
            CHECK(r_hn.state.face.valid);
            CHECK(r_hn.state.face.x == 0.0f && r_hn.state.face.y == 0.0f);
            CHECK(r_hn.state.face.w == 1.0f && r_hn.state.face.h == 1.0f);

            // Extreme-width finite box (3e38f wide, 1px tall) also clamps state.face.{x,w} to 1.0f
            const FaceBox extreme_wide{0.0f, 100.0f, 3.0e38f, 101.0f, 0.95f, false, {}};
            const auto r_ew = framer.update({extreme_wide}, 1280, 720, 1133);
            CHECK(r_ew.state.face.valid);
            CHECK(r_ew.state.face.x == 1.0f && r_ew.state.face.w == 1.0f);
            CHECK(r_ew.state.face.y >= 0.0f && r_ew.state.face.y <= 1.0f);
            CHECK(r_ew.state.face.h >= 0.0f && r_ew.state.face.h <= 1.0f);
        }
    }

    // (c) Asymmetric landmark anchoring & extreme-landmark cand_cy overflow fallback
    {
        AutoFrameConfig cfg;
        cfg.face_fill = 0.35f;
        cfg.headroom = 0.40f;
        cfg.min_zoom = 1.0f;
        cfg.max_zoom = 2.5f;
        cfg.deadzone = 0.0f;

        FaceBox box_only{590.0f, 250.0f, 690.0f, 390.0f, 0.98f, false, {}};
        FaceBox asym_lm = box_only;
        asym_lm.has_landmarks = true;
        asym_lm.landmarks = {{{660.0f, 270.0f}, {700.0f, 270.0f}, {690.0f, 300.0f},
                              {665.0f, 340.0f}, {695.0f, 340.0f}}};

        AutoFramer f_box(cfg);
        AutoFramer f_lm(cfg);
        const auto r_box = f_box.update({box_only}, 1280, 720, 1000);
        const auto r_lm = f_lm.update({asym_lm}, 1280, 720, 1000);
        // Eyes/nose shifted right (+40/+50px) and up -> crop shifts right & up relative to plain box center
        CHECK(r_lm.crop_px.x > r_box.crop_px.x + 15.0f);
        CHECK(r_lm.crop_px.y < r_box.crop_px.y - 10.0f);

        // Extreme landmark cand_cy overflow (eye_mid_y + 0.16 * box_h -> +Inf) falls back to box_cx/box_cy
        AutoFrameConfig port_cfg;
        port_cfg.target_aspect = 0.5f; // max_w = 360, half_tw = 180 -> cx in [180, 1100]
        port_cfg.min_zoom = 1.0f;
        port_cfg.max_zoom = 2.0f;
        AutoFramer f_ovf(port_cfg);

        FaceBox ovf_lm{639.5f, 0.0f, 640.5f, 3.0e38f, 0.95f, true,
                       {{{1200.0f, 3.3e38f}, {1200.0f, 3.3e38f}, {1200.0f, 3.3e38f},
                         {1200.0f, 3.3e38f}, {1200.0f, 3.3e38f}}}};
        const auto r_ovf = f_ovf.update({ovf_lm}, 1280, 720, 1000);
        CHECK(r_ovf.tracked_face_index == 0);
        // Fallback uses box_cx = 640 (crop_px.x == 460), NOT landmark-pulled cx = 920 (crop_px.x == 740)
        CHECK(std::abs(r_ovf.crop_px.x - 460.0f) < 1.0f);
        CHECK(std::isfinite(r_ovf.crop_px.y) && r_ovf.crop_px.y >= 0.0f);
        CHECK(r_ovf.state.face.x >= 0.0f && r_ovf.state.face.x <= 1.0f);
        CHECK(r_ovf.state.face.y >= 0.0f && r_ovf.state.face.y <= 1.0f);
    }

    // (d) Vertical motion_vy (down & up) and scale-only rvz energy
    {
        auto mk = [](float cx, float cy, float w, float h) {
            return FaceBox{cx - w * 0.5f, cy - h * 0.5f, cx + w * 0.5f, cy + h * 0.5f, 0.96f, false, {}};
        };

        AutoFramer fv;
        int64_t t = 1000;
        fv.update({mk(640.0f, 160.0f, 120.0f, 150.0f)}, 1280, 720, t);
        FramingResult r_down{};
        for (int i = 1; i <= 10; ++i) {
            t += 33;
            r_down = fv.update({mk(640.0f, 160.0f + i * 24.0f, 120.0f, 150.0f)}, 1280, 720, t);
        }
        CHECK(r_down.state.motion_vy > 0.25f);
        CHECK(std::abs(r_down.state.motion_vx) < 0.05f);
        CHECK(r_down.state.motion_energy > 0.25f);

        FramingResult r_up{};
        for (int i = 1; i <= 14; ++i) {
            t += 33;
            r_up = fv.update({mk(640.0f, 400.0f - i * 20.0f, 120.0f, 150.0f)}, 1280, 720, t);
        }
        CHECK(r_up.state.motion_vy < -0.25f);
        CHECK(r_up.state.motion_energy > 0.25f);

        // Scale-only (rvz): stationary center (640, 360) with steadily growing face size
        AutoFramer fs;
        int64_t ts = 1000;
        fs.update({mk(640.0f, 360.0f, 90.0f, 110.0f)}, 1280, 720, ts);
        FramingResult r_scale{};
        for (int i = 1; i <= 10; ++i) {
            ts += 33;
            const float w = 90.0f + i * 16.0f;
            const float h = 110.0f + i * 20.0f;
            r_scale = fs.update({mk(640.0f, 360.0f, w, h)}, 1280, 720, ts);
        }
        CHECK(std::abs(r_scale.state.motion_vx) < 0.05f);
        CHECK(std::abs(r_scale.state.motion_vy) < 0.05f);
        CHECK(r_scale.state.motion_energy > 0.20f);
    }

    // (e) Boundary-contact velocity zeroing on pan & zoom reversal
    {
        AutoFrameConfig bcfg;
        bcfg.face_fill = 0.35f;
        bcfg.min_zoom = 1.0f;
        bcfg.max_zoom = 2.5f;
        bcfg.smooth_tau_sec = 0.12f;
        bcfg.deadzone = 0.0f;
        AutoFramer bf(bcfg);

        // Start zoomed-in near right edge, then grow face (zooming out so right boundary contracts onto cur_cx_)
        FaceBox small_right{1120.0f, 280.0f, 1200.0f, 380.0f, 0.98f, false, {}};
        int64_t t = 1000;
        auto r_edge = bf.update({small_right}, 1280, 720, t);
        for (int i = 0; i < 15; ++i) {
            t += 33;
            r_edge = bf.update({small_right}, 1280, 720, t);
        }
        CHECK(std::abs((r_edge.crop_px.x + r_edge.crop_px.w) - 1280.0f) < 1.0f);

        // Push outward against right border while expanding crop width (triggers boundary clamp & vel_cx_ = 0)
        FaceBox wider_right{1060.0f, 220.0f, 1260.0f, 460.0f, 0.98f, false, {}};
        for (int i = 0; i < 6; ++i) {
            t += 33;
            r_edge = bf.update({wider_right}, 1280, 720, t);
        }
        CHECK(r_edge.crop_px.x + r_edge.crop_px.w <= 1280.01f);

        // Immediately reverse target to far left -> moves strictly left on the very first reversal step
        FaceBox far_left{80.0f, 280.0f, 180.0f, 400.0f, 0.98f, false, {}};
        t += 33;
        const auto r_rev = bf.update({far_left}, 1280, 720, t);
        CHECK(r_rev.crop_px.x < r_edge.crop_px.x);

        // Zoom boundary contact (hit max_zoom = 2.5 -> min_crop_h = 288, then reverse to large face)
        AutoFramer zf(bcfg);
        FaceBox near_min{601.0f, 311.5f, 679.0f, 408.5f, 0.98f, false, {}}; // 78x97 -> desired_h ~= 287.7 <= 288
        FaceBox huge_center{460.0f, 140.0f, 820.0f, 580.0f, 0.98f, false, {}};
        int64_t tz = 1000;
        auto r_zmin = zf.update({near_min}, 1280, 720, tz);
        CHECK(std::abs(r_zmin.crop_px.h - (720.0f / 2.5f)) < 1.0f);
        tz += 33;
        const auto r_zrev = zf.update({huge_center}, 1280, 720, tz);
        CHECK(r_zrev.crop_px.h > r_zmin.crop_px.h);
    }

    // (f) FrameMotionMeter: 349ms non-stall vs 350ms/351ms stall boundary (350*0.001 > 0.35 in binary64)
    //     and 0 < w_sum <= 0.15f velocity decay
    {
        FrameMotionMeter m349;
        FrameMotionMeter m350;
        FrameMotionMeter m351;
        const auto b0 = make_blob(128, 72, 16, 20, 24, 32);
        const auto b1 = make_blob(128, 72, 40, 20, 24, 32);
        const auto b2 = make_blob(128, 72, 88, 20, 24, 32);

        m349.update(b0.data(), 128, 72, 1000);
        m350.update(b0.data(), 128, 72, 1000);
        m351.update(b0.data(), 128, 72, 1000);
        const auto p349 = m349.update(b1.data(), 128, 72, 1033);
        const auto p350 = m350.update(b1.data(), 128, 72, 1033);
        const auto p351 = m351.update(b1.data(), 128, 72, 1033);
        CHECK(p349.energy > 0.15f && std::abs(p349.energy - p351.energy) < 1e-6f);

        // 349ms gap (raw_dt = 0.349 <= 0.35): normal measurement computes positive vx
        const auto s349 = m349.update(b2.data(), 128, 72, 1033 + 349);
        // 350ms (350 * 0.001 > 0.35 in IEEE-754 double) and 351ms: stall branch decays energy & clears centroid
        const auto s350 = m350.update(b2.data(), 128, 72, 1033 + 350);
        const auto s351 = m351.update(b2.data(), 128, 72, 1033 + 351);
        CHECK(s349.vx > 0.10f);
        CHECK(s350.vx == 0.0f && s351.vx == 0.0f);
        CHECK(s349.energy > s350.energy && s349.energy > s351.energy);
        CHECK(s350.energy < p350.energy && s351.energy < p351.energy);

        // 0 < w_sum <= 0.15f velocity decay branch: single grid cell delta (~0.1189 in (0, 0.15])
        FrameMotionMeter msub;
        msub.update(b0.data(), 128, 72, 1000);
        msub.update(b1.data(), 128, 72, 1033);
        const auto s_fast = msub.update(b2.data(), 128, 72, 1066);
        CHECK(s_fast.vx > 0.15f);

        // Perturb only the sample point of grid cell (gx=0, gy=0) -> (sx=2, sy=2) by +40 luma
        // gated = 40/255 - 0.038 ~= 0.1189 -> 0 < w_sum <= 0.15f
        std::vector<uint8_t> sub_thresh = b2;
        const size_t px_off = (static_cast<size_t>(2) * 128 + 2) * 3;
        sub_thresh[px_off + 0] = 60;
        sub_thresh[px_off + 1] = 60;
        sub_thresh[px_off + 2] = 60;
        const auto s_decay = msub.update(sub_thresh.data(), 128, 72, 1100);
        CHECK(s_decay.vx > 0.0f && s_decay.vx < s_fast.vx);
        // Because has_centroid_ was cleared in the else branch, jumping far left on the next frame
        // does not spike negative velocity!
        const auto s_after_clear = msub.update(b0.data(), 128, 72, 1133);
        CHECK(s_after_clear.vx >= 0.0f);
    }

    // (g) blend_frame_motion intermediate smoothstep01 interpolation
    {
        // Exact midpoint of both smoothstep ramps:
        // face_speed = 0.14 in [0.04, 0.24] -> t = 0.5 -> face_dom = 0.5
        // body.energy = 0.125 in [0.05, 0.20] -> t = 0.5 -> body_dom = 0.5
        // w_body = (1 - 0.5) * 0.5 = 0.25
        FramingState st_mid{};
        st_mid.motion_energy = 0.10f;
        st_mid.motion_vx = 0.14f;
        st_mid.motion_vy = 0.0f;
        FrameMotionSample body_mid{0.125f, -0.80f, 0.80f}; // body_vx = -0.10, body_vy = +0.10
        blend_frame_motion(st_mid, body_mid);
        CHECK(std::abs(st_mid.motion_energy - 0.125f) < 1e-5f);
        CHECK(std::abs(st_mid.motion_vx - 0.08f) < 1e-5f);
        CHECK(std::abs(st_mid.motion_vy - 0.025f) < 1e-5f);

        // Asymmetric cubic Hermite check:
        // face_speed = 0.09 -> t_f = 0.25 -> face_dom = 3*(0.25)^2 - 2*(0.25)^3 = 0.15625
        // body.energy = 0.1625 -> t_b = 0.75 -> body_dom = 3*(0.75)^2 - 2*(0.75)^3 = 0.84375
        // w_body = (1 - 0.15625) * 0.84375 = 0.7119140625
        FramingState st_asym{};
        st_asym.motion_energy = 0.20f;
        st_asym.motion_vx = 0.09f;
        st_asym.motion_vy = 0.0f;
        FrameMotionSample body_asym{0.1625f, 1.0f, -0.5f};
        blend_frame_motion(st_asym, body_asym);
        const float w_expected = (1.0f - 0.15625f) * 0.84375f;
        const float exp_vx = 0.09f + (0.1625f - 0.09f) * w_expected;
        const float exp_vy = 0.0f + (-0.08125f - 0.0f) * w_expected;
        CHECK(std::abs(st_asym.motion_energy - 0.20f) < 1e-5f);
        CHECK(std::abs(st_asym.motion_vx - exp_vx) < 1e-5f);
        CHECK(std::abs(st_asym.motion_vy - exp_vy) < 1e-5f);
    }
}

void test_motion_reset_invariants() {
    auto mk_face = [](float cx, float cy, float w, float h) {
        return FaceBox{cx - w * 0.5f, cy - h * 0.5f, cx + w * 0.5f, cy + h * 0.5f, 0.96f, false, {}};
    };

    // (a) AutoFramer resolution change clears stale motion velocity, energy, and last_update_ms
    //     for both enabled and disabled auto-framing modes
    for (bool enabled : {true, false}) {
        AutoFrameConfig cfg;
        cfg.enabled = enabled;
        AutoFramer framer(cfg);

        int64_t t = 5000;
        framer.update({mk_face(300.0f, 360.0f, 140.0f, 170.0f)}, 1280, 720, t);
        FramingResult moving{};
        for (int i = 1; i <= 8; ++i) {
            t += 33;
            moving = framer.update({mk_face(300.0f + i * 40.0f, 360.0f + i * 18.0f, 140.0f, 170.0f)},
                                   1280, 720, t);
        }
        CHECK(moving.state.motion_vx > 0.25f);
        CHECK(moving.state.motion_vy > 0.15f);
        CHECK(moving.state.motion_energy > 0.30f);

        // Resolution switch to 640x480 (forward timestamp) must clear motion telemetry immediately
        // and resume clean tracking within the new frame bounds
        t += 33;
        const auto switched = framer.update({mk_face(320.0f, 240.0f, 90.0f, 110.0f)}, 640, 480, t);
        CHECK(switched.tracked_face_index == 0);
        CHECK(switched.state.tracking);
        CHECK(switched.state.auto_frame == enabled);
        CHECK(switched.crop_px.x >= 0.0f && switched.crop_px.y >= 0.0f);
        CHECK(switched.crop_px.x + switched.crop_px.w <= 640.01f);
        CHECK(switched.crop_px.y + switched.crop_px.h <= 480.01f);
        CHECK(switched.state.motion_vx == 0.0f);
        CHECK(switched.state.motion_vy == 0.0f);
        CHECK(switched.state.motion_energy == 0.0f);

        // Resume tracking cleanly after forward-timestamp resolution switch
        FramingResult moved_fwd = switched;
        for (int i = 1; i <= 6; ++i) {
            t += 33;
            moved_fwd = framer.update({mk_face(320.0f + i * 24.0f, 240.0f, 90.0f, 110.0f)},
                                      640, 480, t);
        }
        CHECK(moved_fwd.tracked_face_index == 0);
        CHECK(moved_fwd.state.motion_vx > 0.20f);
        CHECK(moved_fwd.state.motion_energy > 0.20f);
        if (enabled) {
            CHECK(moved_fwd.crop_px.x > switched.crop_px.x);
        }

        // Resolution switch with a reset/earlier timestamp (t_new = 0 < t) must NOT be blocked
        // by stale last_update_ms, zeroes motion telemetry, resets timestamp watermark, and resumes tracking cleanly
        int64_t t_new = 0;
        const auto switched_early = framer.update({mk_face(500.0f, 540.0f, 200.0f, 240.0f)},
                                                  1920, 1080, t_new);
        CHECK(switched_early.tracked_face_index == 0);
        CHECK(switched_early.state.tracking);
        CHECK(switched_early.state.auto_frame == enabled);
        CHECK(switched_early.state.timestamp_ms == 0);
        CHECK(switched_early.crop_px.x >= 0.0f && switched_early.crop_px.y >= 0.0f);
        CHECK(switched_early.crop_px.x + switched_early.crop_px.w <= 1920.01f);
        CHECK(switched_early.crop_px.y + switched_early.crop_px.h <= 1080.01f);
        CHECK(switched_early.state.motion_vx == 0.0f);
        CHECK(switched_early.state.motion_vy == 0.0f);
        CHECK(switched_early.state.motion_energy == 0.0f);

        // Out-of-order timestamp right after resolution switch never rewinds timestamp_ms
        const auto back_after_switch = framer.update({mk_face(200.0f, 540.0f, 200.0f, 240.0f)},
                                                     1920, 1080, -50);
        CHECK(back_after_switch.state.timestamp_ms == 0);

        FramingResult moved_after{};
        for (int i = 1; i <= 6; ++i) {
            t_new += 33;
            moved_after = framer.update({mk_face(500.0f + i * 60.0f, 540.0f, 200.0f, 240.0f)},
                                        1920, 1080, t_new);
        }
        CHECK(moved_after.tracked_face_index == 0);
        CHECK(moved_after.state.timestamp_ms == t_new);
        CHECK(moved_after.state.motion_vx > 0.20f);
        CHECK(moved_after.state.motion_energy > 0.20f);
        if (enabled) {
            CHECK(moved_after.crop_px.x > switched_early.crop_px.x);
        }

        // Monotonic timestamp_ms across out-of-order frames and post-reset backwards timestamps
        const auto back_mid = framer.update({mk_face(100.0f, 540.0f, 200.0f, 240.0f)},
                                            1920, 1080, t_new - 100);
        CHECK(back_mid.state.timestamp_ms == t_new);
        const auto back_empty = framer.update({}, 1920, 1080, t_new - 200);
        CHECK(back_empty.state.timestamp_ms == t_new);

        framer.reset();
        const auto post_reset_back = framer.update({mk_face(1400.0f, 540.0f, 200.0f, 240.0f)},
                                                   1920, 1080, t_new - 10);
        CHECK(post_reset_back.state.timestamp_ms == t_new);
        CHECK(post_reset_back.state.motion_vx == 0.0f && post_reset_back.state.motion_energy == 0.0f);
        const auto post_reset_fwd = framer.update({mk_face(1400.0f, 540.0f, 200.0f, 240.0f)},
                                                  1920, 1080, t_new + 33);
        CHECK(post_reset_fwd.state.timestamp_ms == t_new + 33);
        CHECK(post_reset_fwd.state.motion_vx == 0.0f && post_reset_fwd.state.motion_energy == 0.0f);
    }

    // (a2) Disabled AutoFramer negative starting timestamps never trip a 0-sentinel watermark
    {
        AutoFrameConfig cfg;
        cfg.enabled = false;
        AutoFramer df(cfg);

        const auto n0 = df.update({mk_face(400.0f, 360.0f, 140.0f, 170.0f)}, 1280, 720, -5000);
        CHECK(n0.state.timestamp_ms == -5000);
        const auto n1 = df.update({mk_face(460.0f, 360.0f, 140.0f, 170.0f)}, 1280, 720, -4967);
        CHECK(n1.state.timestamp_ms == -4967);
        CHECK(n1.state.motion_vx > 0.0f);
        const float saved_vx = n1.state.motion_vx;

        // Backwards negative timestamp preserves timestamp_ms watermark and motion state
        const auto n_back = df.update({mk_face(100.0f, 360.0f, 140.0f, 170.0f)}, 1280, 720, -4990);
        CHECK(n_back.state.timestamp_ms == -4967);
        CHECK(std::abs(n_back.state.motion_vx - saved_vx) < 1e-6f);

        // Duplicate timestamp stays at -4967; forward advances cleanly
        const auto n_dup = df.update({mk_face(460.0f, 360.0f, 140.0f, 170.0f)}, 1280, 720, -4967);
        CHECK(n_dup.state.timestamp_ms == -4967);
        const auto n_fwd = df.update({mk_face(520.0f, 360.0f, 140.0f, 170.0f)}, 1280, 720, -4934);
        CHECK(n_fwd.state.timestamp_ms == -4934);
    }

    // (a3) Enabled AutoFramer negative starting timestamps:
    //      initial acquisition, forward pan/motion tracking, backwards & duplicate timestamp rejection,
    //      lost-hold transition & post-hold recentering, and post-reset recovery
    {
        AutoFrameConfig cfg;
        cfg.enabled = true;
        cfg.face_fill = 0.35f;
        cfg.headroom = 0.40f;
        cfg.min_zoom = 1.0f;
        cfg.max_zoom = 2.5f;
        cfg.smooth_tau_sec = 0.20f;
        cfg.deadzone = 0.04f;
        cfg.lost_hold_ms = 600;
        AutoFramer ef(cfg);

        // Initial acquisition at negative timestamp (-5000 ms)
        int64_t t = -5000;
        const auto r0 = ef.update({mk_face(300.0f, 360.0f, 120.0f, 150.0f)}, 1280, 720, t);
        CHECK(r0.tracked_face_index == 0);
        CHECK(r0.state.auto_frame);
        CHECK(r0.state.tracking && !r0.state.holding);
        CHECK(r0.state.timestamp_ms == -5000);
        CHECK(r0.state.zoom > 1.3f);
        CHECK(r0.state.motion_vx == 0.0f && r0.state.motion_vy == 0.0f && r0.state.motion_energy == 0.0f);
        CHECK(r0.crop_px.x >= 0.0f && r0.crop_px.x + r0.crop_px.w <= 1280.01f);

        // Forward pan & motion tracking across negative timestamps
        FramingResult moving = r0;
        for (int i = 1; i <= 10; ++i) {
            t += 33;
            moving = ef.update({mk_face(300.0f + i * 50.0f, 360.0f, 120.0f, 150.0f)}, 1280, 720, t);
        }
        CHECK(moving.tracked_face_index == 0);
        CHECK(moving.state.tracking && !moving.state.holding);
        CHECK(moving.state.timestamp_ms == t && t < 0);
        CHECK(moving.crop_px.x > r0.crop_px.x + 20.0f);
        CHECK(moving.state.motion_vx > 0.25f);
        CHECK(moving.state.motion_energy > 0.30f);

        // Backwards and duplicate negative timestamps preserve watermark, crop, and motion state
        const CropRect saved_crop = moving.crop_px;
        const float saved_vx = moving.state.motion_vx;
        const float saved_energy = moving.state.motion_energy;

        const auto r_back_face = ef.update({mk_face(120.0f, 360.0f, 120.0f, 150.0f)}, 1280, 720, t - 100);
        CHECK(r_back_face.state.timestamp_ms == t);
        CHECK(std::abs(r_back_face.crop_px.x - saved_crop.x) < 1e-4f);
        CHECK(std::abs(r_back_face.crop_px.y - saved_crop.y) < 1e-4f);
        CHECK(std::abs(r_back_face.crop_px.w - saved_crop.w) < 1e-4f);
        CHECK(std::abs(r_back_face.state.motion_vx - saved_vx) < 1e-6f);
        CHECK(std::abs(r_back_face.state.motion_energy - saved_energy) < 1e-6f);

        const auto r_back_empty = ef.update({}, 1280, 720, t - 200);
        CHECK(r_back_empty.state.timestamp_ms == t);
        CHECK(!r_back_empty.state.tracking && r_back_empty.state.holding);
        CHECK(std::abs(r_back_empty.crop_px.x - saved_crop.x) < 1e-4f);
        CHECK(std::abs(r_back_empty.state.motion_vx - saved_vx) < 1e-6f);

        const auto r_dup = ef.update({mk_face(120.0f, 360.0f, 120.0f, 150.0f)}, 1280, 720, t);
        CHECK(r_dup.state.timestamp_ms == t);
        CHECK(std::abs(r_dup.crop_px.x - saved_crop.x) < 1e-4f);
        CHECK(std::abs(r_dup.crop_px.w - saved_crop.w) < 1e-4f);
        CHECK(std::abs(r_dup.state.motion_vx - saved_vx) < 1e-6f);
        CHECK(std::abs(r_dup.state.motion_energy - saved_energy) < 1e-6f);

        // Next forward negative timestamp advances cleanly
        t += 33;
        const auto r_fwd = ef.update({mk_face(850.0f, 360.0f, 120.0f, 150.0f)}, 1280, 720, t);
        CHECK(r_fwd.state.timestamp_ms == t && t < 0);
        CHECK(r_fwd.state.tracking);
        CHECK(r_fwd.crop_px.x > saved_crop.x);

        // Lost-hold transition within lost_hold_ms (mid-hold and exact boundary)
        const int64_t t_hold_mid = t + cfg.lost_hold_ms / 2;
        const auto r_hold_mid = ef.update({}, 1280, 720, t_hold_mid);
        CHECK(r_hold_mid.tracked_face_index == -1);
        CHECK(!r_hold_mid.state.tracking && r_hold_mid.state.holding);
        CHECK(r_hold_mid.state.timestamp_ms == t_hold_mid && t_hold_mid < 0);
        CHECK(r_hold_mid.state.zoom > 1.2f);

        const int64_t t_hold_edge = t + cfg.lost_hold_ms;
        const auto r_hold_edge = ef.update({}, 1280, 720, t_hold_edge);
        CHECK(!r_hold_edge.state.tracking && r_hold_edge.state.holding);
        CHECK(r_hold_edge.state.timestamp_ms == t_hold_edge && t_hold_edge < 0);
        CHECK(r_hold_edge.state.zoom > 1.2f);

        // Post-hold recentering smoothly zooms all the way back out to full frame (still negative timestamps)
        int64_t t_post = t_hold_edge + 33;
        const auto r_post_start = ef.update({}, 1280, 720, t_post);
        CHECK(!r_post_start.state.tracking && !r_post_start.state.holding);
        CHECK(r_post_start.state.timestamp_ms == t_post && t_post < 0);

        FramingResult r_recentered = r_post_start;
        for (int step = 1; step <= 100; ++step) {
            t_post += 33;
            r_recentered = ef.update({}, 1280, 720, t_post);
        }
        CHECK(!r_recentered.state.tracking && !r_recentered.state.holding);
        CHECK(r_recentered.state.timestamp_ms == t_post && t_post < 0);
        CHECK(r_recentered.state.zoom < 1.01f);
        CHECK(r_recentered.crop_px.w > 1270.0f && r_recentered.crop_px.h > 715.0f);
        CHECK(r_recentered.crop_px.x < 5.0f && r_recentered.crop_px.y < 5.0f);
        CHECK(r_recentered.state.motion_energy == 0.0f && r_recentered.state.motion_vx == 0.0f);

        // Re-acquire off-center right face with motion, then verify post-reset recovery at negative timestamps
        t_post += 33;
        FramingResult pre_reset = ef.update({mk_face(960.0f, 360.0f, 120.0f, 150.0f)}, 1280, 720, t_post);
        for (int i = 1; i <= 5; ++i) {
            t_post += 33;
            pre_reset = ef.update({mk_face(960.0f + i * 24.0f, 360.0f, 120.0f, 150.0f)}, 1280, 720, t_post);
        }
        CHECK(pre_reset.state.tracking && pre_reset.state.motion_vx > 0.15f);
        CHECK(pre_reset.state.timestamp_ms == t_post && t_post < 0);

        ef.reset();

        // Backwards negative timestamp right after reset preserves watermark and zeroed motion
        const auto r_reset_back = ef.update({mk_face(420.0f, 360.0f, 120.0f, 150.0f)}, 1280, 720, t_post - 20);
        CHECK(r_reset_back.state.timestamp_ms == t_post);
        CHECK(r_reset_back.state.motion_vx == 0.0f && r_reset_back.state.motion_energy == 0.0f);

        // Forward negative timestamp after reset re-acquires cleanly and resumes pan/motion tracking
        t_post += 33;
        const auto r_reset_acq = ef.update({mk_face(420.0f, 360.0f, 120.0f, 150.0f)}, 1280, 720, t_post);
        CHECK(r_reset_acq.tracked_face_index == 0);
        CHECK(r_reset_acq.state.tracking && !r_reset_acq.state.holding);
        CHECK(r_reset_acq.state.timestamp_ms == t_post && t_post < 0);
        CHECK(r_reset_acq.state.motion_vx == 0.0f && r_reset_acq.state.motion_energy == 0.0f);

        FramingResult r_reset_track = r_reset_acq;
        for (int i = 1; i <= 8; ++i) {
            t_post += 33;
            r_reset_track = ef.update({mk_face(420.0f - i * 30.0f, 360.0f, 120.0f, 150.0f)}, 1280, 720, t_post);
        }
        CHECK(r_reset_track.tracked_face_index == 0);
        CHECK(r_reset_track.state.tracking && !r_reset_track.state.holding);
        CHECK(r_reset_track.state.timestamp_ms == t_post && t_post < 0);
        CHECK(r_reset_track.crop_px.x < r_reset_acq.crop_px.x - 20.0f);
        CHECK(r_reset_track.state.motion_vx < -0.20f);
        CHECK(r_reset_track.state.motion_energy > 0.20f);
    }

    // (b) FrameMotionMeter resets cleanly on null or undersized frames so the next valid frame
    //     re-seeds instead of diffing against stale prev_ state
    {
        FrameMotionMeter meter;
        const auto b0 = make_blob(128, 72, 16, 20, 24, 32);
        const auto b1 = make_blob(128, 72, 40, 20, 24, 32);
        const auto b2 = make_blob(128, 72, 64, 20, 24, 32);
        const auto b_far = make_blob(128, 72, 96, 40, 24, 32);

        (void)meter.update(b0.data(), 128, 72, 2000);
        (void)meter.update(b1.data(), 128, 72, 2033);
        const auto active = meter.update(b2.data(), 128, 72, 2066);
        CHECK(active.energy > 0.20f && active.vx > 0.15f);

        // Null frame clears prev_, smooth state, and last_ms_
        const auto after_null = meter.update(nullptr, 128, 72, 2100);
        CHECK(after_null.energy == 0.0f && after_null.vx == 0.0f && after_null.vy == 0.0f);

        // Very next valid frame (drastically different content) re-seeds cleanly with zero energy/vel
        const auto reseed_null = meter.update(b_far.data(), 128, 72, 2133);
        CHECK(reseed_null.energy == 0.0f && reseed_null.vx == 0.0f && reseed_null.vy == 0.0f);

        // Subsequent motion measures cleanly from the re-seeded frame
        const auto moved_after_null = meter.update(b0.data(), 128, 72, 2166);
        CHECK(moved_after_null.energy > 0.15f);

        // Undersized frames (31x18 and 32x17) also reset cleanly, including last_ms_
        std::vector<uint8_t> small_w(31 * 18 * 3, 200);
        const auto after_small_w = meter.update(small_w.data(), 31, 18, 2200);
        CHECK(after_small_w.energy == 0.0f && after_small_w.vx == 0.0f && after_small_w.vy == 0.0f);

        // Earlier timestamp after undersized reset still re-seeds and measures fresh motion
        const auto reseed_w = meter.update(b0.data(), 128, 72, 500);
        CHECK(reseed_w.energy == 0.0f && reseed_w.vx == 0.0f && reseed_w.vy == 0.0f);
        const auto moved_w = meter.update(b1.data(), 128, 72, 533);
        CHECK(moved_w.energy > 0.15f);

        std::vector<uint8_t> small_h(32 * 17 * 3, 200);
        const auto after_small_h = meter.update(small_h.data(), 32, 17, 566);
        CHECK(after_small_h.energy == 0.0f && after_small_h.vx == 0.0f && after_small_h.vy == 0.0f);
        const auto reseed_h = meter.update(b_far.data(), 128, 72, 600);
        CHECK(reseed_h.energy == 0.0f && reseed_h.vx == 0.0f && reseed_h.vy == 0.0f);

        // Zero / negative dimensions also reset cleanly and re-seed with zero spike
        const auto moved_h = meter.update(b0.data(), 128, 72, 633);
        CHECK(moved_h.energy > 0.15f);
        const auto after_zero = meter.update(b0.data(), 0, 72, 666);
        CHECK(after_zero.energy == 0.0f && after_zero.vx == 0.0f && after_zero.vy == 0.0f);
        const auto reseed_zero = meter.update(b_far.data(), 128, 72, 700);
        CHECK(reseed_zero.energy == 0.0f && reseed_zero.vx == 0.0f && reseed_zero.vy == 0.0f);
        const auto after_neg = meter.update(b0.data(), 128, -1, 733);
        CHECK(after_neg.energy == 0.0f && after_neg.vx == 0.0f && after_neg.vy == 0.0f);
        const auto reseed_neg = meter.update(b0.data(), 128, 72, 766);
        CHECK(reseed_neg.energy == 0.0f && reseed_neg.vx == 0.0f && reseed_neg.vy == 0.0f);
    }

    // (b2) FrameMotionMeter negative starting timestamps:
    //      initial zero-energy seed, forward centroid velocity, backwards/duplicate timestamp guard,
    //      >350 ms stall decay, and reset recovery
    {
        FrameMotionMeter meter;
        const auto f0 = make_blob(128, 72, 16, 20, 24, 32);
        const auto f1 = make_blob(128, 72, 32, 20, 24, 32);
        const auto f2 = make_blob(128, 72, 48, 20, 24, 32);
        const auto f3 = make_blob(128, 72, 64, 20, 24, 32);
        const auto f4 = make_blob(128, 72, 80, 20, 24, 32);
        const auto f5 = make_blob(128, 72, 96, 20, 24, 32);
        const auto f_far_left = make_blob(128, 72, 4, 20, 24, 32);

        // Initial zero-energy seed at -5000 ms
        const auto s0 = meter.update(f0.data(), 128, 72, -5000);
        CHECK(s0.energy == 0.0f && s0.vx == 0.0f && s0.vy == 0.0f);

        // Forward centroid velocity across negative timestamps
        const auto s1 = meter.update(f1.data(), 128, 72, -4967);
        CHECK(s1.energy > 0.10f);
        const auto s2 = meter.update(f2.data(), 128, 72, -4934);
        CHECK(s2.energy > 0.20f && s2.vx > 0.15f);
        const auto s3 = meter.update(f3.data(), 128, 72, -4901);
        CHECK(s3.energy > 0.20f && s3.vx > 0.20f);

        // Backwards and duplicate negative timestamp guard preserves state without mutating prev_ or last_ms_
        const auto s_back = meter.update(f_far_left.data(), 128, 72, -4950);
        CHECK(std::abs(s_back.energy - s3.energy) < 1e-6f);
        CHECK(std::abs(s_back.vx - s3.vx) < 1e-6f);
        CHECK(std::abs(s_back.vy - s3.vy) < 1e-6f);

        const auto s_dup = meter.update(f_far_left.data(), 128, 72, -4901);
        CHECK(std::abs(s_dup.energy - s3.energy) < 1e-6f);
        CHECK(std::abs(s_dup.vx - s3.vx) < 1e-6f);
        CHECK(std::abs(s_dup.vy - s3.vy) < 1e-6f);

        // Forward recovery after guard: centroid re-seeds cleanly on first frame, tracks velocity on second
        const auto s_fwd1 = meter.update(f4.data(), 128, 72, -4868);
        CHECK(s_fwd1.energy > 0.15f && std::abs(s_fwd1.vx - s3.vx) < 1e-6f);
        const auto s_fwd2 = meter.update(f5.data(), 128, 72, -4835);
        CHECK(s_fwd2.energy > 0.20f && s_fwd2.vx > 0.20f);

        // >350 ms stall (+500 ms) at negative timestamp decays energy & velocity and clears centroid
        const auto s_stall = meter.update(f0.data(), 128, 72, -4335);
        CHECK(s_stall.energy < s_fwd2.energy);
        CHECK(s_stall.vx < s_fwd2.vx && s_stall.vx >= 0.0f);
        // Immediate jump to far left after stall does not spike negative vx (centroid was cleared)
        const auto s_after_stall = meter.update(f_far_left.data(), 128, 72, -4302);
        CHECK(s_after_stall.vx >= 0.0f);

        // Reset recovery at an earlier negative timestamp (-4500 ms < -4302 ms) re-seeds cleanly
        meter.reset();
        const auto r0 = meter.update(f0.data(), 128, 72, -4500);
        CHECK(r0.energy == 0.0f && r0.vx == 0.0f && r0.vy == 0.0f);
        const auto r1 = meter.update(f1.data(), 128, 72, -4467);
        CHECK(r1.energy > 0.10f);
        const auto r2 = meter.update(f2.data(), 128, 72, -4434);
        CHECK(r2.energy > 0.20f && r2.vx > 0.15f);
    }
}

void test_framer_time_window_and_thin_sources() {
    auto mk_face = [](float cx, float cy, float w, float h, float score = 0.95f) {
        return FaceBox{cx - w * 0.5f, cy - h * 0.5f, cx + w * 0.5f, cy + h * 0.5f, score, false, {}};
    };

    // (a) FramingState::timestamp_ms monotonicity on backwards timestamps (both enabled & disabled modes)
    for (bool enabled : {true, false}) {
        AutoFrameConfig cfg;
        cfg.enabled = enabled;
        AutoFramer framer(cfg);

        const auto f0 = framer.update({mk_face(420.0f, 360.0f, 120.0f, 150.0f)}, 1280, 720, 2000);
        CHECK(f0.state.timestamp_ms == 2000);
        const auto f1 = framer.update({mk_face(520.0f, 360.0f, 120.0f, 150.0f)}, 1280, 720, 2033);
        CHECK(f1.state.timestamp_ms == 2033);
        const auto saved_crop = f1.crop_px;
        const float saved_vx = f1.state.motion_vx;

        // Backwards timestamp with face and without face never rewinds timestamp_ms
        const auto f_back_face = framer.update({mk_face(960.0f, 360.0f, 120.0f, 150.0f)}, 1280, 720, 1500);
        CHECK(f_back_face.state.timestamp_ms == 2033);
        CHECK(std::abs(f_back_face.crop_px.x - saved_crop.x) < 1e-4f);
        CHECK(std::abs(f_back_face.state.motion_vx - saved_vx) < 1e-6f);

        const auto f_back_empty = framer.update({}, 1280, 720, 1200);
        CHECK(f_back_empty.state.timestamp_ms == 2033);

        // Duplicate timestamp stays at 2033; forward timestamp advances cleanly
        const auto f_dup = framer.update({mk_face(520.0f, 360.0f, 120.0f, 150.0f)}, 1280, 720, 2033);
        CHECK(f_dup.state.timestamp_ms == 2033);
        const auto f_fwd = framer.update({mk_face(560.0f, 360.0f, 120.0f, 150.0f)}, 1280, 720, 2066);
        CHECK(f_fwd.state.timestamp_ms == 2066);
    }

    // (b) select_face() continuity-window expiration (exact std::max(1500, lost_hold_ms) boundary)
    {
        // Face A (smaller, left) wins under proximity bonus; Face B (larger, far right) wins without continuity
        const FaceBox face_a = mk_face(200.0f, 360.0f, 100.0f, 120.0f, 0.90f);
        const FaceBox face_b = mk_face(1040.0f, 360.0f, 150.0f, 180.0f, 0.95f);

        for (int64_t lost_hold_ms : {int64_t{500}, int64_t{2500}}) {
            const int64_t window_ms = std::max<int64_t>(1500, lost_hold_ms);

            // At exact boundary (elapsed == window_ms): continuity STILL active -> keeps Face A (index 0)
            {
                AutoFrameConfig cfg;
                cfg.lost_hold_ms = lost_hold_ms;
                AutoFramer f(cfg);
                CHECK(f.update({face_a}, 1280, 720, 1000).tracked_face_index == 0);
                const auto r_at = f.update({face_a, face_b}, 1280, 720, 1000 + window_ms);
                CHECK(r_at.tracked_face_index == 0);
            }

            // 1ms past window (elapsed == window_ms + 1): continuity EXPIRED -> switches to larger Face B (index 1)
            {
                AutoFrameConfig cfg;
                cfg.lost_hold_ms = lost_hold_ms;
                AutoFramer f(cfg);
                CHECK(f.update({face_a}, 1280, 720, 1000).tracked_face_index == 0);
                const auto r_past = f.update({face_a, face_b}, 1280, 720, 1000 + window_ms + 1);
                CHECK(r_past.tracked_face_index == 1);
            }
        }
    }

    // (c) Locked min_zoom == max_zoom == 2.0f face-lost centering
    {
        AutoFrameConfig cfg;
        cfg.min_zoom = 2.0f;
        cfg.max_zoom = 2.0f;
        cfg.smooth_tau_sec = 0.20f;
        cfg.deadzone = 0.05f;
        cfg.lost_hold_ms = 300;
        AutoFramer f(cfg);

        // Track face near bottom-right corner so 2x crop (640x360) is clearly off-center
        const FaceBox corner_face = mk_face(1120.0f, 540.0f, 120.0f, 150.0f, 0.98f);
        const auto r0 = f.update({corner_face}, 1280, 720, 1000);
        CHECK(r0.state.tracking);
        CHECK(std::abs(r0.state.zoom - 2.0f) < 1e-3f);
        CHECK(std::abs(r0.crop_px.w - 640.0f) < 1.0f && std::abs(r0.crop_px.h - 360.0f) < 1.0f);
        CHECK(r0.crop_px.x > 550.0f && r0.crop_px.y > 280.0f);

        // Within lost_hold_ms: holds off-center at locked 2.0x zoom
        const auto r_hold = f.update({}, 1280, 720, 1150);
        CHECK(!r_hold.state.tracking && r_hold.state.holding);
        CHECK(std::abs(r_hold.state.zoom - 2.0f) < 1e-3f);
        CHECK(std::abs(r_hold.crop_px.x - r0.crop_px.x) < 1.0f);

        // Past lost_hold_ms: smoothly centers crop at (320, 180) while keeping zoom locked at 2.0x
        FramingResult r_center = r_hold;
        for (int step = 1; step <= 120; ++step) {
            r_center = f.update({}, 1280, 720, 1350 + step * 33);
        }
        CHECK(!r_center.state.tracking && !r_center.state.holding);
        CHECK(std::abs(r_center.state.zoom - 2.0f) < 1e-3f);
        CHECK(std::abs(r_center.crop_px.w - 640.0f) < 1.0f && std::abs(r_center.crop_px.h - 360.0f) < 1.0f);
        CHECK(std::abs(r_center.crop_px.x - 320.0f) < 2.0f);
        CHECK(std::abs(r_center.crop_px.y - 180.0f) < 2.0f);
        CHECK(std::abs(r_center.state.x - 0.25f) < 0.005f && std::abs(r_center.state.y - 0.25f) < 0.005f);
    }

    // (d) 1px-axis sources (1x1, 1280x1, 1x720) with explicit target_aspect (0.2f, 1.0f, 5.0f)
    {
        const std::pair<int, int> thin_dims[] = {
            {1, 1},
            {1280, 1},
            {1, 720},
        };
        const float aspects[] = {0.2f, 1.0f, 5.0f};
        for (const auto& [w, h] : thin_dims) {
            const float sw = static_cast<float>(w);
            const float sh = static_cast<float>(h);
            const std::vector<uint8_t> src_rgb(static_cast<size_t>(w) * static_cast<size_t>(h) * 3, 180);
            std::vector<uint8_t> dst_rgb(16 * 16 * 3, 0);

            for (float ar : aspects) {
                for (bool enabled : {true, false}) {
                    AutoFrameConfig cfg;
                    cfg.enabled = enabled;
                    cfg.target_aspect = ar;
                    AutoFramer f(cfg);

                    FaceBox fb{sw * 0.2f, sh * 0.2f, sw * 0.8f, sh * 0.8f, 0.95f, false, {}};
                    for (int step = 0; step < 3; ++step) {
                        const auto r = (step < 2)
                                           ? f.update({fb}, w, h, 1000 + step * 33)
                                           : f.update({}, w, h, 1000 + step * 33);
                        CHECK(std::isfinite(r.crop_px.x) && r.crop_px.x >= 0.0f && !std::signbit(r.crop_px.x));
                        CHECK(std::isfinite(r.crop_px.y) && r.crop_px.y >= 0.0f && !std::signbit(r.crop_px.y));
                        CHECK(std::isfinite(r.crop_px.w) && r.crop_px.w > 0.0f && r.crop_px.w <= sw + 1e-4f);
                        CHECK(std::isfinite(r.crop_px.h) && r.crop_px.h > 0.0f && r.crop_px.h <= sh + 1e-4f);
                        CHECK(r.crop_px.x + r.crop_px.w <= sw + 1e-3f);
                        CHECK(r.crop_px.y + r.crop_px.h <= sh + 1e-3f);
                        CHECK(std::isfinite(r.state.x) && r.state.x >= 0.0f && !std::signbit(r.state.x));
                        CHECK(std::isfinite(r.state.y) && r.state.y >= 0.0f && !std::signbit(r.state.y));
                        CHECK(std::isfinite(r.state.w) && r.state.w > 0.0f && r.state.w <= 1.0f + 1e-4f);
                        CHECK(std::isfinite(r.state.h) && r.state.h > 0.0f && r.state.h <= 1.0f + 1e-4f);
                        CHECK(std::isfinite(r.state.zoom) && r.state.zoom > 0.0f);
                        const std::string json = framing_state_to_json(r.state);
                        CHECK(json.find("nan") == std::string::npos);
                        CHECK(json.find("inf") == std::string::npos);
                        CHECK(json.find("-0.0000") == std::string::npos);

                        crop_and_resize_rgb(src_rgb.data(), w, h, r.crop_px, dst_rgb.data(), 16, 16);
                        CHECK(dst_rgb[0] == 180 && dst_rgb.back() == 180);
                    }
                }
            }
        }
    }
}

void test_framing_sequence() {
    FramingSequence sequence;
    FramingState state;
    state.tracking = true;
    state.x = 0.2f;
    state.y = 0.1f;
    state.w = 0.6f;
    state.h = 0.6f;
    state.zoom = 1.65f;
    state.motion_vx = 0.5f;
    state.motion_vy = -0.3f;
    state.motion_energy = 0.8f;
    state.face = {true, 0.5f, 0.5f, 0.2f, 0.3f};
    state.face_rel = {true, 0.5f, 0.5f, 0.3f, 0.4f};
    state.timestamp_ms = 1000;
    state.seq = 10;
    const FramingState shown = sequence.next(state);
    CHECK(shown.seq == 10 && shown.tracking && shown.face.valid && shown.motion_energy == 0.8f);

    // No frames: the crop stays, the face and the movement do not
    const auto settled = sequence.settle(true, false, 1500);
    CHECK(settled && settled->seq == 11 && settled->timestamp_ms == 1500);
    CHECK(settled->camera_enabled && !settled->auto_frame);
    CHECK(!settled->tracking && !settled->holding && !settled->face.valid && !settled->face_rel.valid);
    CHECK(settled->motion_vx == 0.0f && settled->motion_vy == 0.0f && settled->motion_energy == 0.0f);
    CHECK(settled->x == 0.2f && settled->y == 0.1f && settled->w == 0.6f && settled->h == 0.6f && settled->zoom == 1.65f);
    CHECK(!sequence.settle(true, false, 2000)); // once per outage

    // The framer still counts 11, but overlays have seen that number
    state.seq = 11;
    CHECK(sequence.next(state).seq == 12);
    state.seq = 0; // states without a framer have no number of their own
    CHECK(sequence.next(state).seq == 13);
    const auto again = sequence.settle(false, true, 3000);
    CHECK(again && again->seq == 14 && !again->camera_enabled && again->auto_frame);

    // An outage before the first frame
    CHECK(FramingSequence{}.settle(true, true, 100)->seq == 1);
}

} // namespace

int main() {
    test_parsers_and_output_dimensions();
    const ofe::FramingResult r0 = test_auto_framer_tracking_and_disabled();
    const std::vector<uint8_t> jpg = test_crop_and_jpeg_encoder();
    test_obs_server_module_decoupling(r0, jpg);
    test_motion_telemetry_and_one_euro_safety();
    test_frame_motion_meter();
    test_rounding_stalls_and_degenerate_inputs();
    test_async_video_worker_and_jpeg_edges();
    test_numeric_and_ubsan_hardening();
    test_bilinear_crop_and_reset_clamps();
    test_numerical_stability_and_overflow_safety();
    test_resize_matches_reference();
    test_blur_leaves_out_the_person_on_both_sides();
    test_sharpen_does_not_depend_on_position();
    test_capture_health_state_machine();
    test_post_reset_blink_clamping_motion_and_blending();
    test_motion_reset_invariants();
    test_framer_time_window_and_thin_sources();
    test_framing_sequence();

    std::cout << "All auto-framer, CaptureHealth, JPEG, and decoupled ObsServer tests passed!\n";
    return 0;
}
