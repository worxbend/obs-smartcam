// The whole program with real models on the CPU, playing the test photo as a camera, used over HTTP like
// OBS and the control buttons do. Under TSan this covers all of its threads at once.
#include "test_live_helpers.hpp"
#include "test_process.hpp"

#include <cmath>
#include <csignal>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

class App {
public:
    App(const std::string& bin, const std::vector<std::string>& extra_args)
        : port_(free_port()), process_(bin, arguments(port_, extra_args)) {
        // Loading the models takes long under a sanitizer
        expect("the server starts", [&] { return reachable(); }, std::chrono::seconds(60));
    }

    int port() const { return port_; }

    std::string get(const std::string& path) {
        if (!reachable()) fail("the program still answers");
        return http_body(port_, path);
    }

    bool shows(const std::string& path, const std::string& text) { return get(path).find(text) != std::string::npos; }

    void post(const std::string& path) {
        if (!reachable() || !http_request(port_, "POST", path).starts_with("HTTP/1.1 200")) fail("POST " + path);
    }

    template <typename Pred>
    void expect(const std::string& what, Pred&& pred, std::chrono::milliseconds limit = std::chrono::seconds(30)) {
        if (!wait_for(pred, limit)) fail(what);
    }

    // Ctrl+C: must end cleanly and without a word on stderr (where sanitizers report). Returns stdout.
    std::string stop() {
        process_.send_signal(SIGINT);
        const CmdResult res = process_.finish();
        if (res.exit_code != 0 || !res.err.empty()) report(res, "a clean end after SIGINT");
        return res.out;
    }

private:
    static std::vector<std::string> arguments(int port, const std::vector<std::string>& extra) {
        const std::string models = SMARTCAM_MODELS_DIR;
        std::vector<std::string> args = {
            "--cpu", "--threads", "2", "--models-dir", models, "--replay", models + "/test.jpg", "--fps", "15",
            "--threshold", "0.2", "--emotions", "all", "--port", std::to_string(port)};
        args.insert(args.end(), extra.begin(), extra.end());
        return args;
    }

    bool reachable() const {
        const int fd = connect_local(port_);
        if (fd >= 0) ::close(fd);
        return fd >= 0;
    }

    [[noreturn]] void fail(const std::string& what) {
        process_.send_signal(SIGTERM);
        report(process_.finish(), what);
    }

    [[noreturn]] static void report(const CmdResult& res, const std::string& what) {
        std::cerr << "FAIL: expected " << what << "\nexit code " << res.exit_code << ", signal " << res.term_sig
                  << "\n--- stdout\n" << res.out << "\n--- stderr\n" << res.err << "\n";
        std::exit(1);
    }

    int port_;
    Process process_;
};

ofe::FrameRGB snapshot(App& app) {
    ofe::FrameRGB picture;
    app.expect("a snapshot", [&] { return decode_jpeg(app.get("/snapshot.jpg"), picture); });
    CHECK(picture.width == 640 && picture.height == 426);
    return picture;
}

bool is_green(const ofe::FrameRGB& p, int x, int y) {
    const uint8_t* px = &p.data[static_cast<size_t>(y * p.width + x) * 3];
    return px[0] < 25 && std::abs(px[1] - 177) < 25 && std::abs(px[2] - 64) < 25;
}

void test_all_features(const std::string& bin) {
    App app(bin, {"--watermark", "--calibrate-ms", "60000"}); // starts with a calibration, so long that only a reset ends it
    const std::string health = app.get("/health");
    for (const char* feature : {"emotion", "camera", "auto_frame", "reactions"}) {
        CHECK(health.find("\"" + std::string(feature) + "\":true") != std::string::npos);
    }

    CHECK(app.shows("/watermark.svg", "<path"));

    const auto shows_anger = [&] {
        const std::string emotion = app.get("/api/emotion/state");
        return emotion.find("\"visible\":true") != std::string::npos && emotion.find("\"Anger\"") != std::string::npos;
    };
    const auto tracks_face = [&] {
        const std::string framing = app.get("/api/framing/state");
        return framing.find("\"tracking\":true") != std::string::npos && framing.find("\"face\":{\"valid\":true") != std::string::npos &&
               std::abs(json_number(framing, "x", "\"face\":") - 0.618) < 0.02 && std::abs(json_number(framing, "y", "\"face\":") - 0.456) < 0.02;
    };
    const auto calibrates = [&] {
        const std::string emotion = app.get("/api/emotion/state");
        return emotion.find("\"calibrating\":true") != std::string::npos && emotion.find("\"visible\":false") != std::string::npos;
    };
    app.expect("the calibration at the start", calibrates);
    app.post("/api/calibrate/reset");
    app.expect("the emotion of the face after the calibration reset", shows_anger);
    app.expect("the face to be tracked", tracks_face);

    CHECK(!is_green(snapshot(app), 0, 0));
    {
        VideoViewer viewer(app.port());
        ofe::FrameRGB picture;
        for (int i = 0; i < 2; ++i) CHECK(viewer.next(picture) && picture.width == 640 && picture.height == 426);
    }

    app.post("/api/reactions/trigger?name=fireworks");
    app.expect("the fireworks", [&] {
        const std::string reaction = app.get("/api/reactions/state");
        return reaction.find("\"active\":true") != std::string::npos && reaction.find("\"fireworks\"") != std::string::npos;
    });
    app.expect("the fireworks to end", [&] { return app.shows("/api/reactions/state", "\"active\":false"); });

    app.post("/api/framing/reset");
    const double seq = json_number(app.get("/api/framing/state"), "seq");
    app.expect("new frames after the reset", [&] { return json_number(app.get("/api/framing/state"), "seq") > seq + 2; });
    app.expect("the face to be tracked after the reset", tracks_face);

    app.post("/api/calibrate");
    app.expect("another calibration", calibrates);

    const std::string out = app.stop();
    // The photo stands still, so only the program itself can tell that the framing started over
    CHECK(out.find("Auto-framing reset.") != std::string::npos);
}

void test_background_removal(const std::string& bin) {
    const std::string svg_path = empty_home() + "/emotion.svg";
    const auto svg_has_face = [&] {
        std::ifstream in(svg_path);
        return std::string(std::istreambuf_iterator<char>(in), {}).find("<path") != std::string::npos;
    };
    App app(bin, {"--remove-background", "--quiet", "--out-svg", svg_path});
    app.expect("the emotion next to the background removal", [&] { return app.shows("/api/emotion/state", "\"visible\":true"); });
    app.expect("the emotion in the SVG file", svg_has_face);
    const std::string no_watermark = app.get("/watermark.svg");
    CHECK(no_watermark.starts_with("<svg") && no_watermark.find("<path") == std::string::npos);
    const ofe::FrameRGB picture = snapshot(app);
    CHECK(is_green(picture, 0, 0) && !is_green(picture, 390, 200)); // the wall is gone, the face is not
    app.stop();
    CHECK(std::filesystem::exists(svg_path) && !svg_has_face()); // OBS must not keep showing the last emotion
}

} // namespace

int main(int argc, char** argv) {
    CHECK(argc >= 2);
    const std::string bin = std::filesystem::absolute(argv[1]).string();
    test_all_features(bin);
    test_background_removal(bin);
    std::error_code ec;
    std::filesystem::remove_all(empty_home(), ec);
    std::cout << "All live app tests passed!\n";
    return 0;
}
