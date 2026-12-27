#include "capture/capture_health.hpp"
#include "capture/jpeg_encoder.hpp"
#include "cli_runtime.hpp"
#include "test_hands.hpp"
#include "test_http_helpers.hpp"

#include <cerrno>
#include <climits>
#include <csignal>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <poll.h>
#include <sstream>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace {

struct CmdResult {
    int exit_code = -1;
    bool signaled = false;
    int term_sig = 0;
    std::string out;
    std::string err;
};

struct RunBinaryOptions {
    std::filesystem::path cwd{};
    int signal_on_trigger = 0;
    std::string trigger_substring{};
};

// Stands in for the user's home, so that models installed there are never picked up.
const std::string& empty_home() {
    static const std::string dir = [] {
        std::string tmpl = (std::filesystem::temp_directory_path() / "smartcam_home_XXXXXX").string();
        CHECK(::mkdtemp(tmpl.data()) != nullptr);
        return tmpl;
    }();
    return dir;
}

CmdResult run_binary(const std::string& bin_path,
                     const std::vector<std::string>& args,
                     const RunBinaryOptions& opts = {}) {
    int out_pipe[2] = {-1, -1};
    int err_pipe[2] = {-1, -1};
    CHECK(::pipe(out_pipe) == 0);
    CHECK(::pipe(err_pipe) == 0);
    const std::string& home = empty_home();

    const pid_t pid = ::fork();
    CHECK(pid >= 0);

    if (pid == 0) {
        ::dup2(out_pipe[1], STDOUT_FILENO);
        ::dup2(err_pipe[1], STDERR_FILENO);
        ::close(out_pipe[0]);
        ::close(out_pipe[1]);
        ::close(err_pipe[0]);
        ::close(err_pipe[1]);
        if (!opts.cwd.empty() && ::chdir(opts.cwd.c_str()) != 0) {
            _exit(126);
        }
        if (::setenv("HOME", home.c_str(), 1) != 0 || ::setenv("XDG_DATA_HOME", home.c_str(), 1) != 0) {
            _exit(126);
        }

        std::vector<char*> argv;
        argv.reserve(args.size() + 2);
        argv.push_back(const_cast<char*>(bin_path.c_str()));
        for (const auto& a : args) {
            argv.push_back(const_cast<char*>(a.c_str()));
        }
        argv.push_back(nullptr);
        ::execv(bin_path.c_str(), argv.data());
        _exit(127);
    }

    ::close(out_pipe[1]);
    ::close(err_pipe[1]);

    CmdResult res;
    bool signal_sent = false;
    pollfd pfds[2] = {
        {out_pipe[0], POLLIN, 0},
        {err_pipe[0], POLLIN, 0},
    };
    int open_fds = 2;
    char buf[4096];
    while (open_fds > 0) {
        const int pr = ::poll(pfds, 2, 45000);
        if (pr < 0 && errno == EINTR) continue;
        CHECK(pr > 0);
        for (int i = 0; i < 2; ++i) {
            if (pfds[i].fd < 0) continue;
            if ((pfds[i].revents & (POLLIN | POLLHUP | POLLERR)) != 0) {
                const ssize_t n = ::read(pfds[i].fd, buf, sizeof(buf));
                if (n > 0) {
                    (i == 0 ? res.out : res.err).append(buf, static_cast<size_t>(n));
                    if (i == 0 && opts.signal_on_trigger != 0 && !signal_sent &&
                        res.out.find(opts.trigger_substring) != std::string::npos) {
                        CHECK(::kill(pid, opts.signal_on_trigger) == 0);
                        signal_sent = true;
                    }
                } else if (n == 0 || (n < 0 && errno != EINTR)) {
                    ::close(pfds[i].fd);
                    pfds[i].fd = -1;
                    --open_fds;
                }
            }
        }
    }

    int status = 0;
    while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    if (WIFEXITED(status)) {
        res.exit_code = WEXITSTATUS(status);
    } else if (WIFSIGNALED(status)) {
        res.signaled = true;
        res.term_sig = WTERMSIG(status);
    }
    if (opts.signal_on_trigger != 0) {
        CHECK(signal_sent);
    }
    return res;
}

void write_dummy_model_pair(const std::filesystem::path& dir, const std::string& stem) {
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    CHECK(!ec);
    {
        std::ofstream p(dir / (stem + ".ncnn.param"));
        p << "7767517\n0 0\n";
    }
    {
        std::ofstream b(dir / (stem + ".ncnn.bin"), std::ios::binary);
        b << "bin";
    }
}

void test_device_selection_seam() {
    const std::vector<ofe::VideoDeviceInfo> sample_devs = {
        {0, "/dev/video0", "Front Cam", "uvcvideo", "usb-0", {"MJPG", "YUYV"}},
        {1, "/dev/video2", "USB Cam", "uvcvideo", "usb-1", {"MJPG"}},
        {2, "/dev/video4", "Capture Card", "uvcvideo", "usb-2", {"YUYV"}},
    };

    // Explicit /dev/ path bypasses list_devices completely
    {
        bool listed = false;
        ofe::DeviceSelectIO io{
            [&]() {
                listed = true;
                return sample_devs;
            },
            []() { return true; },
            []() { return ofe::InputWaitStatus::Ready; },
            []() { return false; },
            nullptr,
            nullptr,
        };
        std::string chosen;
        std::string err;
        CHECK(ofe::select_device("/dev/video9", io, chosen, err));
        CHECK(chosen == "/dev/video9");
        CHECK(!listed);
    }

    // Invalid explicit --device fails before listing devices
    {
        bool listed = false;
        ofe::DeviceSelectIO io{
            [&]() {
                listed = true;
                return sample_devs;
            },
            []() { return true; },
            []() { return ofe::InputWaitStatus::Ready; },
            []() { return false; },
            nullptr,
            nullptr,
        };
        std::string chosen;
        std::string err;
        CHECK(!ofe::select_device("bad0", io, chosen, err));
        CHECK(err.find("Invalid --device argument: bad0") != std::string::npos);
        CHECK(!listed);
    }

    // Explicit valid / out-of-range numeric index
    {
        ofe::DeviceSelectIO io{
            [&]() { return sample_devs; },
            []() { return true; },
            []() { return ofe::InputWaitStatus::Ready; },
            []() { return false; },
            nullptr,
            nullptr,
        };
        std::string chosen;
        std::string err;
        CHECK(ofe::select_device("1", io, chosen, err));
        CHECK(chosen == "/dev/video2");

        CHECK(!ofe::select_device("7", io, chosen, err));
        CHECK(err.find("Device index out of range: 7") != std::string::npos);
    }

    // Empty device list
    {
        ofe::DeviceSelectIO io{
            []() { return std::vector<ofe::VideoDeviceInfo>{}; },
            []() { return true; },
            []() { return ofe::InputWaitStatus::Ready; },
            []() { return false; },
            nullptr,
            nullptr,
        };
        std::string chosen;
        std::string err;
        CHECK(!ofe::select_device("", io, chosen, err));
        CHECK(err.find("No V4L2 video capture devices found") != std::string::npos);
    }

    // Non-interactive stdin auto-selects first device
    {
        std::ostringstream out;
        ofe::DeviceSelectIO io{
            [&]() { return sample_devs; },
            []() { return false; },
            []() { return ofe::InputWaitStatus::Ready; },
            []() { return false; },
            nullptr,
            &out,
        };
        std::string chosen;
        std::string err;
        CHECK(ofe::select_device("", io, chosen, err));
        CHECK(chosen == "/dev/video0");
        CHECK(out.str().find("Non-interactive stdin: auto-selected [0] /dev/video0") != std::string::npos);
    }

    // Interactive: default Enter (empty line and whitespace-only line)
    for (const char* input_line : {"\n", "   \t \n"}) {
        std::istringstream in(input_line);
        std::ostringstream out;
        ofe::DeviceSelectIO io{
            [&]() { return sample_devs; },
            []() { return true; },
            []() { return ofe::InputWaitStatus::Ready; },
            []() { return false; },
            &in,
            &out,
        };
        std::string chosen;
        std::string err;
        CHECK(ofe::select_device("", io, chosen, err));
        CHECK(chosen == "/dev/video0");
        CHECK(out.str().find("Select device index [0]: ") != std::string::npos);
    }

    // Interactive: valid index (including surrounding whitespace)
    {
        std::istringstream in(" 2 \n");
        std::ostringstream out;
        ofe::DeviceSelectIO io{
            [&]() { return sample_devs; },
            []() { return true; },
            []() { return ofe::InputWaitStatus::Ready; },
            []() { return false; },
            &in,
            &out,
        };
        std::string chosen;
        std::string err;
        CHECK(ofe::select_device("", io, chosen, err));
        CHECK(chosen == "/dev/video4");
    }

    // Interactive: out-of-range index
    {
        std::istringstream in("99\n");
        std::ostringstream out;
        ofe::DeviceSelectIO io{
            [&]() { return sample_devs; },
            []() { return true; },
            []() { return ofe::InputWaitStatus::Ready; },
            []() { return false; },
            &in,
            &out,
        };
        std::string chosen;
        std::string err;
        CHECK(!ofe::select_device("", io, chosen, err));
        CHECK(err == "Invalid selection: 99");
    }

    // Interactive: non-numeric / malformed inputs
    for (const char* bad_input : {"abc\n", "-1\n", "+0\n", "1abc\n"}) {
        std::istringstream in(bad_input);
        std::ostringstream out;
        ofe::DeviceSelectIO io{
            [&]() { return sample_devs; },
            []() { return true; },
            []() { return ofe::InputWaitStatus::Ready; },
            []() { return false; },
            &in,
            &out,
        };
        std::string chosen;
        std::string err;
        CHECK(!ofe::select_device("", io, chosen, err));
        CHECK(err.find("Invalid numeric selection:") != std::string::npos);
    }

    // Interactive: EOF on stdin
    {
        std::istringstream in("");
        std::ostringstream out;
        ofe::DeviceSelectIO io{
            [&]() { return sample_devs; },
            []() { return true; },
            []() { return ofe::InputWaitStatus::Ready; },
            []() { return false; },
            &in,
            &out,
        };
        std::string chosen;
        std::string err;
        CHECK(!ofe::select_device("", io, chosen, err));
        CHECK(err.find("EOF or read error") != std::string::npos);
    }

    // Interactive: poll error on stdin
    {
        std::istringstream in("0\n");
        std::ostringstream out;
        ofe::DeviceSelectIO io{
            [&]() { return sample_devs; },
            []() { return true; },
            []() { return ofe::InputWaitStatus::Error; },
            []() { return false; },
            &in,
            &out,
        };
        std::string chosen;
        std::string err;
        CHECK(!ofe::select_device("", io, chosen, err));
        CHECK(err.find("poll error on stdin") != std::string::npos);
    }

    // Interactive: interrupted during wait_for_input prints trailing '\n'
    {
        bool stopped = false;
        std::istringstream in("0\n");
        std::ostringstream out;
        ofe::DeviceSelectIO io{
            [&]() { return sample_devs; },
            []() { return true; },
            [&]() {
                stopped = true;
                return ofe::InputWaitStatus::Interrupted;
            },
            [&]() { return stopped; },
            &in,
            &out,
        };
        std::string chosen;
        std::string err;
        CHECK(!ofe::select_device("", io, chosen, err));
        CHECK(err == "Interrupted");
        CHECK(out.str().find("Select device index [0]: \n") != std::string::npos);
    }

    // Interactive: interrupted during stdin getline prints trailing '\n'
    {
        bool stopped = false;
        std::istringstream in("");
        std::ostringstream out;
        ofe::DeviceSelectIO io{
            [&]() { return sample_devs; },
            []() { return true; },
            [&]() {
                stopped = true;
                return ofe::InputWaitStatus::Ready;
            },
            [&]() { return stopped; },
            &in,
            &out,
        };
        std::string chosen;
        std::string err;
        CHECK(!ofe::select_device("", io, chosen, err));
        CHECK(err == "Interrupted");
        CHECK(out.str().find("Select device index [0]: \n") != std::string::npos);
    }
}

void test_find_models_dir_seam(const std::filesystem::path& tmp_dir, const std::string& tag) {
    const auto root = tmp_dir / ("smartcam_b04_find_models_" + tag);
    std::error_code ec;
    std::filesystem::remove_all(root, ec);

    const auto bin_dir = root / "bin";
    const auto fake_exe = bin_dir / "obs-smartcam";
    const auto exe_models = bin_dir / "models";
    const auto parent_models = root / "models";
    const auto argv_dir = root / "argv_root";
    const auto argv_exe = argv_dir / "obs-smartcam";
    const auto argv_models = argv_dir / "models";

    std::filesystem::create_directories(bin_dir, ec);
    CHECK(!ec);
    std::filesystem::create_directories(argv_dir, ec);
    CHECK(!ec);

    // Explicit --models-dir wins immediately
    CHECK(ofe::find_models_dir(nullptr, "/custom/models", fake_exe) == "/custom/models");

    // Empty candidates fall back to "models" even with nullptr argv0
    const auto saved_cwd = std::filesystem::current_path(ec);
    CHECK(!ec);
    const auto isolated_cwd = root / "cwd";
    std::filesystem::create_directories(isolated_cwd, ec);
    CHECK(!ec);
    std::filesystem::current_path(isolated_cwd, ec);
    CHECK(!ec);

    CHECK(ofe::find_models_dir(nullptr, "", fake_exe) == "models");
    CHECK(ofe::find_models_dir(nullptr, "", std::filesystem::path{}) == "models");

    // Dangling .param without .bin and directory-named pairs in exe_models are ignored
    std::filesystem::create_directories(exe_models / "scrfd_10g_kps.ncnn.param", ec);
    std::filesystem::create_directories(exe_models / "scrfd_10g_kps.ncnn.bin", ec);
    {
        std::ofstream dangling(exe_models / "RetinaFace_mobile320.ncnn.param");
        dangling << "7767517\n0 0\n";
    }
    // Partial hand pair (palm_full without hand_full) must NOT match
    write_dummy_model_pair(exe_models, "palm_full");
    CHECK(ofe::find_models_dir(nullptr, "", fake_exe) == "models");

    // Parent models directory with complete emotion pair is found
    write_dummy_model_pair(parent_models, "enet_b0_8_best_vgaf");
    CHECK(ofe::find_models_dir(nullptr, "", fake_exe) == parent_models.string());

    // Completing hand_full in exe_models promotes exe_models over parent_models
    write_dummy_model_pair(exe_models, "hand_full");
    CHECK(ofe::find_models_dir(nullptr, "", fake_exe) == exe_models.string());

    // Empty exe_path_override simulates /proc/self/exe failure -> uses argv0 parent / models
    write_dummy_model_pair(argv_models, "mbf_va_mtl");
    CHECK(ofe::find_models_dir(argv_exe.c_str(), "", std::filesystem::path{}) == argv_models.string());

    std::filesystem::current_path(saved_cwd, ec);
    std::filesystem::remove_all(root, ec);
}

struct FakeEmotionTrigger {
    int64_t hold_until_ms = 0;
    ofe::EmotionState st{};
    int clear_calls = 0;

    ofe::EmotionState update_no_face(int64_t now_ms) {
        if (!st.visible || now_ms >= hold_until_ms) {
            st.visible = false;
            st.emotion_index = ofe::kNeutralEmotionIndex;
            st.emotion = "Neutral";
            st.emoji = "😐";
            st.confidence = 0.0f;
            st.valence = 0.0f;
            st.arousal = 0.0f;
        }
        st.enabled = true;
        st.face_box.valid = false;
        st.framed_box.valid = false;
        st.timestamp_ms = now_ms;
        ++st.seq;
        return st;
    }

    void clear_active() {
        ++clear_calls;
        hold_until_ms = 0;
        st.visible = false;
        st.emotion_index = ofe::kNeutralEmotionIndex;
        st.emotion = "Neutral";
        st.emoji = "😐";
        st.confidence = 0.0f;
        st.face_box.valid = false;
        st.framed_box.valid = false;
    }
};

struct FakeCalibrator {
    bool calibrating = false;
    int start_calls = 0;
    int reset_calls = 0;
    int64_t last_start_ms = 0;

    bool is_calibrating() const { return calibrating; }
    void start(int64_t now_ms) {
        calibrating = true;
        ++start_calls;
        last_start_ms = now_ms;
    }
    void reset() {
        calibrating = false;
        ++reset_calls;
    }
};

struct FakeAutoFramer {
    int reset_calls = 0;
    void reset() { ++reset_calls; }
};

struct FakeReactionTrigger {
    ofe::ReactionState st{};
    int64_t active_until_ms = 0;
    int expire_calls = 0;

    ofe::ReactionState update(const std::vector<ofe::HandLandmarks>& hands, int, int, int64_t now_ms) {
        st.hands_detected = static_cast<int>(hands.size());
        expire_active(now_ms);
        return st;
    }

    bool expire_active(int64_t now_ms) {
        ++expire_calls;
        if (!st.active || now_ms < active_until_ms) {
            return false;
        }
        st.active = false;
        st.timestamp_ms = now_ms;
        ++st.seq;
        return true;
    }

    ofe::ReactionState trigger_manual(ofe::ReactionKind kind, int64_t now_ms) {
        st.active = (kind != ofe::ReactionKind::None);
        st.reaction = kind;
        st.reaction_id = (kind == ofe::ReactionKind::Fireworks) ? "fireworks" : "none";
        st.timestamp_ms = now_ms;
        ++st.trigger_id;
        ++st.seq;
        active_until_ms = now_ms + 3500;
        return st;
    }

    const ofe::ReactionState& state() const { return st; }
};

struct FakeControlPublisher {
    bool req_calibrate = false;
    bool req_calibrate_reset = false;
    bool req_framing_reset = false;
    ofe::ReactionKind req_manual_reaction = ofe::ReactionKind::None;

    std::vector<ofe::EmotionState> published_emotions;
    std::vector<ofe::ReactionState> published_reactions;
    std::vector<ofe::FramingState> published_framings;

    bool take_calibrate_request() {
        const bool v = req_calibrate;
        req_calibrate = false;
        return v;
    }
    bool take_calibrate_reset_request() {
        const bool v = req_calibrate_reset;
        req_calibrate_reset = false;
        return v;
    }
    bool take_framing_reset_request() {
        const bool v = req_framing_reset;
        req_framing_reset = false;
        return v;
    }
    ofe::ReactionKind take_manual_reaction_request() {
        const auto v = req_manual_reaction;
        req_manual_reaction = ofe::ReactionKind::None;
        return v;
    }
    void publish_emotion(const ofe::EmotionState& st) { published_emotions.push_back(st); }
    void publish_reaction(const ofe::ReactionState& st) { published_reactions.push_back(st); }
    void publish_framing(const ofe::FramingState& st) { published_framings.push_back(st); }
};

void test_runtime_seams_and_capture_loss() {
    // sanitize_emotion_index bounds checking (R04-06)
    for (int i = 0; i < ofe::kNumEmotions; ++i) {
        CHECK(ofe::sanitize_emotion_index(i) == i);
    }
    CHECK(ofe::sanitize_emotion_index(-1) == ofe::kNeutralEmotionIndex);
    CHECK(ofe::sanitize_emotion_index(ofe::kNumEmotions) == ofe::kNeutralEmotionIndex);
    CHECK(ofe::sanitize_emotion_index(INT_MIN) == ofe::kNeutralEmotionIndex);
    CHECK(ofe::sanitize_emotion_index(INT_MAX) == ofe::kNeutralEmotionIndex);

    // Skipped-frame reaction expiry helper publishes exactly once on true -> false
    {
        FakeReactionTrigger rt;
        FakeControlPublisher pub;
        rt.trigger_manual(ofe::ReactionKind::Fireworks, 1000);
        CHECK(!ofe::expire_reaction_if_elapsed(rt, pub, 4499));
        CHECK(pub.published_reactions.empty());
        CHECK(ofe::expire_reaction_if_elapsed(rt, pub, 4500));
        CHECK(pub.published_reactions.size() == 1);
        CHECK(!pub.published_reactions.back().active);
        CHECK(!ofe::expire_reaction_if_elapsed(rt, pub, 5000));
        CHECK(pub.published_reactions.size() == 1);
    }

    // Capture-loss state settling across retries (R04-02)
    {
        ofe::FrameMotionMeter motion;
        std::vector<uint8_t> dark(64 * 36 * 3, 20);
        std::vector<uint8_t> bright(64 * 36 * 3, 230);
        motion.update(dark.data(), 64, 36, 100);
        const auto active_motion = motion.update(bright.data(), 64, 36, 133);
        CHECK(active_motion.energy > 0.1f);

        FakeEmotionTrigger emo_trigger;
        emo_trigger.hold_until_ms = 2500;
        emo_trigger.st.enabled = true;
        emo_trigger.st.visible = true;
        emo_trigger.st.emotion_index = 4;
        emo_trigger.st.emotion = "Happiness";
        emo_trigger.st.emoji = "😄";
        emo_trigger.st.confidence = 0.91f;
        emo_trigger.st.face_box = {true, 0.5f, 0.5f, 0.2f, 0.3f};
        emo_trigger.st.framed_box = {true, 0.5f, 0.5f, 0.3f, 0.4f};
        ofe::EmotionState emo_state = emo_trigger.st;

        FakeCalibrator cal;
        FakeReactionTrigger react_trigger;
        react_trigger.trigger_manual(ofe::ReactionKind::Fireworks, 1000); // expires at 4500

        ofe::FramingState last_framing{};
        last_framing.camera_enabled = true;
        last_framing.auto_frame = true;
        last_framing.tracking = true;
        last_framing.holding = false;
        last_framing.x = 0.2f;
        last_framing.y = 0.1f;
        last_framing.w = 0.6f;
        last_framing.h = 0.6f;
        last_framing.zoom = 1.65f;
        last_framing.motion_vx = 0.5f;
        last_framing.motion_vy = -0.3f;
        last_framing.motion_energy = 0.8f;
        last_framing.face = {true, 0.5f, 0.5f, 0.2f, 0.3f};
        last_framing.face_rel = {true, 0.5f, 0.5f, 0.3f, 0.4f};
        last_framing.seq = 10;
        uint64_t framing_seq = 10;
        bool framing_settled = false;

        FakeControlPublisher pub;
        ofe::CaptureLossContext<FakeEmotionTrigger, FakeCalibrator,
                                FakeReactionTrigger, FakeControlPublisher>
            ctx{
                .camera_enabled = true,
                .auto_frame_enabled = true,
                .emotion_enabled = true,
                .reactions_active = true,
                .frame_motion = motion,
                .emotion_trigger = emo_trigger,
                .calibrator = cal,
                .emotion_state = emo_state,
                .reaction_trigger = react_trigger,
                .last_framing_state = last_framing,
                .framing_seq = framing_seq,
                .framing_settled = framing_settled,
                .publisher = pub,
            };

        // Retry 1 (t=1500, inside emotion hold & before reaction expiry):
        // resets motion, clears stale face box while preserving visible=true, settles framing once.
        const auto r1 = ofe::settle_capture_loss_state(ctx, 1500);
        CHECK(r1.published_emotion);
        CHECK(!r1.published_reaction);
        CHECK(r1.published_framing);
        CHECK(emo_state.visible);
        CHECK(!emo_state.face_box.valid);
        CHECK(!emo_state.framed_box.valid);
        CHECK(pub.published_framings.size() == 1);
        const auto& settled_f = pub.published_framings.back();
        CHECK(!settled_f.tracking);
        CHECK(!settled_f.holding);
        CHECK(settled_f.motion_vx == 0.0f);
        CHECK(settled_f.motion_vy == 0.0f);
        CHECK(settled_f.motion_energy == 0.0f);
        CHECK(!settled_f.face.valid);
        CHECK(!settled_f.face_rel.valid);
        CHECK(settled_f.x == 0.2f && settled_f.zoom == 1.65f);
        CHECK(settled_f.seq == 11);
        // Verify FrameMotionMeter was actually reset (first update after reset returns zero energy)
        const auto post_reset_motion = motion.update(bright.data(), 64, 36, 1533);
        CHECK(post_reset_motion.energy == 0.0f);

        // Retry 2 (t=2000, still inside hold & before reaction expiry): no duplicate publishes
        const auto r2 = ofe::settle_capture_loss_state(ctx, 2000);
        CHECK(!r2.published_emotion);
        CHECK(!r2.published_reaction);
        CHECK(!r2.published_framing);

        // Retry 3 (t=2600, emotion hold expired): emotion transitions visible true -> false
        const auto r3 = ofe::settle_capture_loss_state(ctx, 2600);
        CHECK(r3.published_emotion);
        CHECK(!r3.published_reaction);
        CHECK(!r3.published_framing);
        CHECK(!emo_state.visible);
        CHECK(emo_state.emotion_index == ofe::kNeutralEmotionIndex);
        CHECK(pub.published_emotions.size() == 2);

        // Retry 4 (t=4600, reaction expired): reaction transitions active true -> false
        const auto r4 = ofe::settle_capture_loss_state(ctx, 4600);
        CHECK(!r4.published_emotion);
        CHECK(r4.published_reaction);
        CHECK(!r4.published_framing);
        CHECK(pub.published_reactions.size() == 1);
        CHECK(!pub.published_reactions.back().active);

        // Calibrating state is preserved across capture loss (visible forced false)
        cal.calibrating = true;
        emo_state.calibrating = true;
        emo_state.face_box.valid = true;
        const auto r5 = ofe::settle_capture_loss_state(ctx, 5000);
        CHECK(r5.published_emotion);
        CHECK(emo_state.calibrating);
        CHECK(!emo_state.visible);
    }

    // A gesture seen just before the camera was lost must be held again afterwards: the outage is not hold time
    {
        const std::vector<ofe::HandLandmarks> thumbs_up{ofe::make_thumbs_up(320.0f, 240.0f)};
        ofe::FrameMotionMeter motion;
        FakeEmotionTrigger emo_trigger;
        FakeCalibrator cal;
        ofe::EmotionState emo_state{};
        ofe::ReactionTrigger reactions;
        ofe::FramingState last_framing{};
        uint64_t framing_seq = 0;
        bool framing_settled = false;
        FakeControlPublisher pub;
        ofe::CaptureLossContext<FakeEmotionTrigger, FakeCalibrator, ofe::ReactionTrigger, FakeControlPublisher>
            ctx{
                .emotion_enabled = false,
                .reactions_active = true,
                .reopening = true,
                .frame_motion = motion,
                .emotion_trigger = emo_trigger,
                .calibrator = cal,
                .emotion_state = emo_state,
                .reaction_trigger = reactions,
                .last_framing_state = last_framing,
                .framing_seq = framing_seq,
                .framing_settled = framing_settled,
                .publisher = pub,
            };

        CHECK(reactions.update(thumbs_up, 640, 480, 1000).candidate_id == "thumbs_up");
        const auto lost = ofe::settle_capture_loss_state(ctx, 1100);
        CHECK(lost.published_reaction);
        CHECK(pub.published_reactions.size() == 1 && pub.published_reactions.back().hands_detected == 0);
        CHECK(!ofe::settle_capture_loss_state(ctx, 2100).published_reaction);

        CHECK(!reactions.update(thumbs_up, 640, 480, 5000).active);
        CHECK(!reactions.update(thumbs_up, 640, 480, 5700).active);
        CHECK(reactions.update(thumbs_up, 640, 480, 5750).active);

        // Late frames are not an outage: a slow camera can still hold a gesture
        ofe::ReactionTrigger slow;
        ofe::CaptureLossContext<FakeEmotionTrigger, FakeCalibrator, ofe::ReactionTrigger, FakeControlPublisher>
            slow_ctx{
                .reactions_active = true,
                .frame_motion = motion,
                .emotion_trigger = emo_trigger,
                .calibrator = cal,
                .emotion_state = emo_state,
                .reaction_trigger = slow,
                .last_framing_state = last_framing,
                .framing_seq = framing_seq,
                .framing_settled = framing_settled,
                .publisher = pub,
            };
        slow.update(thumbs_up, 640, 480, 1000);
        ofe::settle_capture_loss_state(slow_ctx, 1500);
        CHECK(slow.update(thumbs_up, 640, 480, 2000).active);
    }

    // Control request polling helper
    {
        FakeEmotionTrigger emo_trigger;
        FakeCalibrator cal;
        ofe::EmotionState emo_state{};
        FakeAutoFramer framer;
        ofe::FrameMotionMeter motion;
        FakeReactionTrigger react_trigger;
        FakeControlPublisher server;
        server.req_calibrate = true;
        server.req_framing_reset = true;
        server.req_manual_reaction = ofe::ReactionKind::Fireworks;

        ofe::ControlPollContext<FakeEmotionTrigger, FakeCalibrator, FakeAutoFramer,
                                FakeReactionTrigger, FakeControlPublisher>
            ctx{
                .emotion_enabled = true,
                .camera_enabled = true,
                .reactions_active = true,
                .emotion_trigger = emo_trigger,
                .calibrator = cal,
                .emotion_state = emo_state,
                .auto_framer = framer,
                .frame_motion = motion,
                .reaction_trigger = react_trigger,
                .server = server,
            };
        const auto res = ofe::apply_control_requests(ctx, 2000);
        CHECK(res.calibration_started);
        CHECK(!res.calibration_reset);
        CHECK(res.framing_reset);
        CHECK(res.manual_reaction == ofe::ReactionKind::Fireworks);
        CHECK(cal.calibrating);
        CHECK(emo_state.calibrating);
        CHECK(framer.reset_calls == 1);
        CHECK(server.published_emotions.size() == 1);
        CHECK(server.published_reactions.size() == 1);
        CHECK(server.published_reactions.back().active);

        server.req_calibrate_reset = true;
        const auto res2 = ofe::apply_control_requests(ctx, 2500);
        CHECK(res2.calibration_reset);
        CHECK(!cal.calibrating);
        CHECK(!emo_state.calibrating);
        CHECK(server.published_emotions.size() == 2);
    }
}

void test_stall_retry_state_settlement() {
    // Mirrors LiveSessionPipeline::handle_grab_failure() branching directly on CaptureHealth's
    // consolidated GrabFailureDecision::should_settle policy (R04-02).
    static_assert(ofe::CaptureHealth::kGrabStallSettleMs == 350);

    struct StallFixture {
        ofe::CaptureHealth health{};
        ofe::FrameMotionMeter motion{};
        FakeEmotionTrigger emo_trigger{};
        FakeCalibrator cal{};
        ofe::EmotionState emo_state{};
        FakeReactionTrigger react_trigger{};
        ofe::FramingState last_framing{};
        uint64_t framing_seq = 20;
        bool framing_settled = false;
        FakeControlPublisher pub{};
        std::vector<uint8_t> dark = std::vector<uint8_t>(64 * 36 * 3, 20);
        std::vector<uint8_t> bright = std::vector<uint8_t>(64 * 36 * 3, 230);

        StallFixture() {
            motion.update(dark.data(), 64, 36, 100);
            const auto m = motion.update(bright.data(), 64, 36, 133);
            CHECK(m.energy > 0.1f);

            emo_trigger.hold_until_ms = 2000;
            emo_trigger.st.enabled = true;
            emo_trigger.st.visible = true;
            emo_trigger.st.emotion_index = 4;
            emo_trigger.st.emotion = "Happiness";
            emo_trigger.st.emoji = "😄";
            emo_trigger.st.confidence = 0.88f;
            emo_trigger.st.face_box = {true, 0.5f, 0.5f, 0.2f, 0.3f};
            emo_trigger.st.framed_box = {true, 0.5f, 0.5f, 0.3f, 0.4f};
            emo_state = emo_trigger.st;

            react_trigger.trigger_manual(ofe::ReactionKind::Fireworks, 1000); // expires at 4500

            last_framing.camera_enabled = true;
            last_framing.auto_frame = true;
            last_framing.tracking = true;
            last_framing.holding = false;
            last_framing.x = 0.15f;
            last_framing.y = 0.10f;
            last_framing.w = 0.70f;
            last_framing.h = 0.70f;
            last_framing.zoom = 1.42f;
            last_framing.motion_vx = 0.45f;
            last_framing.motion_vy = -0.25f;
            last_framing.motion_energy = 0.75f;
            last_framing.face = {true, 0.5f, 0.5f, 0.2f, 0.3f};
            last_framing.face_rel = {true, 0.5f, 0.5f, 0.3f, 0.4f};
            last_framing.seq = framing_seq;
        }

        struct FailureStep {
            ofe::GrabFailureDecision decision{};
            ofe::CaptureLossSettleResult settle{};
        };

        FailureStep on_grab_failure(int64_t now_ms, int64_t elapsed_ms, bool disconnected = false) {
            const auto dec = health.classify_grab_failure(now_ms, elapsed_ms, disconnected);
            FailureStep step{dec, {}};
            if (dec.should_settle) {
                ofe::CaptureLossContext<FakeEmotionTrigger, FakeCalibrator,
                                        FakeReactionTrigger, FakeControlPublisher>
                    ctx{
                        .camera_enabled = true,
                        .auto_frame_enabled = true,
                        .emotion_enabled = true,
                        .reactions_active = true,
                        .frame_motion = motion,
                        .emotion_trigger = emo_trigger,
                        .calibrator = cal,
                        .emotion_state = emo_state,
                        .reaction_trigger = react_trigger,
                        .last_framing_state = last_framing,
                        .framing_seq = framing_seq,
                        .framing_settled = framing_settled,
                        .publisher = pub,
                    };
                step.settle = ofe::settle_capture_loss_state(ctx, now_ms);
            }
            return step;
        }
    };

    // Case A: Crossing the stall duration threshold (>= 350ms) settles stale states via decision.should_settle
    {
        StallFixture fx;
        // Sub-threshold failure (349ms, error #1 < 4) -> should_settle == false
        const auto s_sub = fx.on_grab_failure(1500, 349);
        CHECK(s_sub.decision.action == ofe::GrabFailureAction::Retry);
        CHECK(!s_sub.decision.should_settle);
        CHECK(!s_sub.settle.published_emotion && !s_sub.settle.published_reaction && !s_sub.settle.published_framing);
        CHECK(fx.last_framing.tracking && fx.last_framing.motion_energy > 0.5f);
        CHECK(fx.emo_state.face_box.valid && fx.emo_state.visible);

        // Stall-duration failure (350ms, error #2 < 4) -> should_settle == true, settles immediately
        const auto s_stall = fx.on_grab_failure(1850, 350);
        CHECK(s_stall.decision.action == ofe::GrabFailureAction::Retry);
        CHECK(s_stall.decision.should_settle);
        CHECK(s_stall.settle.published_emotion && !s_stall.settle.published_reaction && s_stall.settle.published_framing);
        CHECK(fx.emo_state.visible && !fx.emo_state.face_box.valid && !fx.emo_state.framed_box.valid);
        CHECK(!fx.last_framing.tracking && !fx.last_framing.holding);
        CHECK(fx.last_framing.motion_vx == 0.0f && fx.last_framing.motion_vy == 0.0f &&
              fx.last_framing.motion_energy == 0.0f);
        CHECK(!fx.last_framing.face.valid && !fx.last_framing.face_rel.valid);
        CHECK(fx.last_framing.seq == 21);
        CHECK(fx.motion.update(fx.bright.data(), 64, 36, 1883).energy == 0.0f);

        // Subsequent stall retries past emotion hold (2000) and reaction expiry (4500) settle both cleanly
        const auto s_emo_exp = fx.on_grab_failure(2200, 350);
        CHECK(s_emo_exp.decision.action == ofe::GrabFailureAction::Retry && s_emo_exp.decision.should_settle);
        CHECK(s_emo_exp.settle.published_emotion && !s_emo_exp.settle.published_reaction &&
              !s_emo_exp.settle.published_framing);
        CHECK(!fx.emo_state.visible && fx.emo_state.emotion_index == ofe::kNeutralEmotionIndex);

        const auto s_react_exp = fx.on_grab_failure(4600, 500);
        CHECK(s_react_exp.decision.action == ofe::GrabFailureAction::Retry && s_react_exp.decision.should_settle);
        CHECK(!s_react_exp.settle.published_emotion && s_react_exp.settle.published_reaction &&
              !s_react_exp.settle.published_framing);
        CHECK(!fx.pub.published_reactions.back().active);
    }

    // Case B: Crossing consecutive-error threshold (4) with short failures (< 350ms) sets should_settle
    {
        StallFixture fx;
        // Errors 1..3 with short elapsed_ms (< 350ms) -> should_settle == false
        for (int i = 1; i <= 3; ++i) {
            const auto s = fx.on_grab_failure(1500 + i * 50, 20);
            CHECK(s.decision.action == ofe::GrabFailureAction::Retry);
            CHECK(!s.decision.should_settle);
            CHECK(!s.settle.published_emotion && !s.settle.published_reaction && !s.settle.published_framing);
            CHECK(fx.health.consecutive_errors() == i);
        }
        CHECK(fx.last_framing.tracking && fx.emo_state.face_box.valid);

        // Error #4 (consecutive_errors == kLogErrorThreshold) with short elapsed_ms (20ms < 350ms) -> should_settle == true
        const auto s4 = fx.on_grab_failure(2100, 20); // also past emotion hold_until_ms (2000)
        CHECK(fx.health.consecutive_errors() == ofe::CaptureHealth::kLogErrorThreshold);
        CHECK(s4.decision.action == ofe::GrabFailureAction::Retry && s4.decision.should_settle);
        CHECK(s4.settle.published_emotion && !s4.settle.published_reaction && s4.settle.published_framing);
        CHECK(!fx.emo_state.visible && fx.emo_state.emotion_index == ofe::kNeutralEmotionIndex);
        CHECK(!fx.last_framing.tracking && fx.last_framing.motion_energy == 0.0f);
        CHECK(fx.last_framing.seq == 21);

        // Error #5 past reaction active_until (4500) expires stale reaction while still in Retry
        const auto s5 = fx.on_grab_failure(4550, 20);
        CHECK(s5.decision.action == ofe::GrabFailureAction::Retry && s5.decision.should_settle);
        CHECK(!s5.settle.published_emotion && s5.settle.published_reaction && !s5.settle.published_framing);
        CHECK(!fx.pub.published_reactions.back().active);

        // After recovery (record_success + new frame), a later stall settles again with monotonic seq
        fx.health.record_success();
        fx.framing_settled = false;
        fx.last_framing.tracking = true;
        fx.last_framing.motion_energy = 0.6f;
        const auto s_rec = fx.on_grab_failure(5000, 400);
        CHECK(s_rec.decision.action == ofe::GrabFailureAction::Retry && s_rec.decision.should_settle);
        CHECK(s_rec.settle.published_framing && !fx.last_framing.tracking && fx.last_framing.motion_energy == 0.0f);
        CHECK(fx.last_framing.seq == 22);
    }

    // Case C: Immediate disconnect (Reopen) sets should_settle == true even at 0ms elapsed
    {
        StallFixture fx;
        const auto s_disc = fx.on_grab_failure(1500, 0, true);
        CHECK(s_disc.decision.action == ofe::GrabFailureAction::Reopen && s_disc.decision.should_settle);
        CHECK(s_disc.settle.published_emotion && s_disc.settle.published_framing);
        CHECK(!fx.last_framing.tracking && fx.last_framing.motion_energy == 0.0f);
    }
}

} // namespace

int main(int argc, char** argv) {
    CHECK(argc >= 2);
    const std::string bin = std::filesystem::absolute(argv[1]).string();
    CHECK(std::filesystem::exists(bin));

#ifndef SMARTCAM_MODELS_DIR
#define SMARTCAM_MODELS_DIR "models"
#endif

    const auto tmp_dir = std::filesystem::temp_directory_path();
    const std::string tag = std::to_string(::getpid());

    // 0. Direct unit tests for extracted CLI runtime seams (R04-01..06)
    test_device_selection_seam();
    test_find_models_dir_seam(tmp_dir, tag);
    test_runtime_seams_and_capture_loss();
    test_stall_retry_state_settlement();

    // 1. Immediate CLI flags
    bool has_embedded_models = false;
    {
        const auto ver = run_binary(bin, {"--version"});
        CHECK(ver.exit_code == 0);
        CHECK(ver.out.find("obs-smartcam ") != std::string::npos);
        has_embedded_models = (ver.out.find("embedded models") != std::string::npos);

        const auto help = run_binary(bin, {"--help"});
        CHECK(help.exit_code == 0);
        CHECK(help.out.find("Usage:") != std::string::npos);
    }

    // Create temporary valid JPEG and empty models directory for offline tests
    const auto valid_jpg = tmp_dir / ("smartcam_b04_valid_" + tag + ".jpg");
    const auto empty_models = tmp_dir / ("smartcam_b04_empty_models_" + tag);
    std::error_code ec;
    std::filesystem::create_directories(empty_models, ec);
    {
        ofe::JpegEncoder enc;
        std::vector<uint8_t> rgb(64 * 48 * 3, 128);
        std::vector<uint8_t> jpg;
        std::string jerr;
        CHECK(enc.encode_rgb(rgb.data(), 64, 48, 85, jpg, jerr));
        std::ofstream ofs(valid_jpg, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(jpg.data()), static_cast<std::streamsize>(jpg.size()));
    }

    // 2. Fail-fast --image readability validation BEFORE model loading
    {
        const auto r = run_binary(bin, {
            "--image", (tmp_dir / ("does_not_exist_b04_" + tag + ".jpg")).string(),
            "--models-dir", empty_models.string(),
        });
        CHECK(r.exit_code == 1);
        CHECK(r.err.find("Failed to open JPEG file") != std::string::npos);
        CHECK(r.out.find("Loaded models") == std::string::npos);
    }

    // 3. Fail-fast strict --device index parsing BEFORE model loading (R04-03)
    {
        for (const char* bad_dev : {"0abc", "-1", "+0", "999999999999999"}) {
            const std::string bad_str(bad_dev);
            const auto r = run_binary(bin, {
                "--device", bad_str,
                "--models-dir", empty_models.string(),
            });
            CHECK(r.exit_code == 1);
            CHECK(r.err.find("Invalid --device argument: " + bad_str) != std::string::npos);
            CHECK(r.out.find("Loaded models") == std::string::npos);
        }
    }

    // 4. Explicit /dev/ path bypasses list_video_devices() and reaches camera.open()
    {
        const std::string fake_dev = "/dev/nonexistent_smartcam_video_" + tag;
        const auto r = run_binary(bin, {
            "--device", fake_dev,
            "--no-auto-frame",
            "--no-emotion",
            "--no-reactions",
        });
        CHECK(r.exit_code == 1);
        CHECK(r.out.find("Loaded models : none") != std::string::npos);
        CHECK(r.err.find("Cannot open " + fake_dev) != std::string::npos);
        CHECK(r.err.find("No V4L2 video capture devices found") == std::string::npos);
    }

    // 5. Zero-idle model loading: --no-auto-frame --no-emotion skips SCRFD completely
    {
        const auto r_passthrough = run_binary(bin, {
            "--camera",
            "--no-auto-frame",
            "--no-emotion",
            "--no-reactions",
            "--image", valid_jpg.string(),
        });
        CHECK(r_passthrough.exit_code == 0);
        CHECK(r_passthrough.out.find("Loaded models : none") != std::string::npos);
        CHECK(r_passthrough.out.find("SCRFD") == std::string::npos);
        CHECK(r_passthrough.out.find("RetinaFace") == std::string::npos);
        CHECK(r_passthrough.out.find("MediaPipe Hands") == std::string::npos);

        // Reactions + static camera (--no-auto-frame --no-emotion): loads ONLY hand models, zero face models
        std::vector<std::string> react_args = {
            "--camera",
            "--no-auto-frame",
            "--no-emotion",
            "--reactions",
            "--cpu",
            "--image", valid_jpg.string(),
        };
        if (!has_embedded_models) {
            react_args.push_back("--models-dir");
            react_args.push_back(SMARTCAM_MODELS_DIR);
        }
        const auto r_react_cam = run_binary(bin, react_args);
        CHECK(r_react_cam.exit_code == 0);
        CHECK(r_react_cam.out.find("MediaPipe Hands") != std::string::npos);
        CHECK(r_react_cam.out.find("Hands detected:") != std::string::npos);
        CHECK(r_react_cam.out.find("SCRFD") == std::string::npos);
        CHECK(r_react_cam.out.find("RetinaFace") == std::string::npos);
        CHECK(r_react_cam.out.find("enet_b0") == std::string::npos);
        CHECK(r_react_cam.out.find("mbf_va_mtl") == std::string::npos);
    }

    // 6. Fail-fast when --no-camera --no-emotion --reactions has no hand models available on disk
    {
        const auto r_empty = run_binary(bin, {
            "--no-camera",
            "--no-emotion",
            "--reactions",
            "--models-dir", empty_models.string(),
            "--image", valid_jpg.string(),
        });
        CHECK(r_empty.exit_code == 1);
        CHECK(r_empty.err.find("disabling reactions module") != std::string::npos);
        CHECK(r_empty.err.find("No active modules") != std::string::npos);
    }

    // 7. Full single-image pipeline with all models (exercises bounded embedded load_from_memory + no-face path)
    {
        std::vector<std::string> full_args = {
            "--cpu",
            "--image", valid_jpg.string(),
        };
        if (!has_embedded_models) {
            full_args.push_back("--models-dir");
            full_args.push_back(SMARTCAM_MODELS_DIR);
        }
        const auto r_full = run_binary(bin, full_args);
        CHECK(r_full.exit_code == 0);
        CHECK(r_full.out.find("Loaded models :") != std::string::npos);
        CHECK(r_full.out.find("No face detected in ") != std::string::npos);
        CHECK(r_full.out.find("Hands detected:") != std::string::npos);
    }

    // 7b. Face-detected + emotion + crop formatting path on models/test.jpg (R04-06)
    {
        const auto test_jpg = std::filesystem::path(SMARTCAM_MODELS_DIR) / "test.jpg";
        CHECK(std::filesystem::exists(test_jpg));

        std::vector<std::string> face_args = {
            "--cpu",
            "--image", test_jpg.string(),
        };
        if (!has_embedded_models) {
            face_args.push_back("--models-dir");
            face_args.push_back(SMARTCAM_MODELS_DIR);
        }
        const auto r_face = run_binary(bin, face_args);
        CHECK(r_face.exit_code == 0);
        CHECK(r_face.err.empty());
        CHECK(r_face.out.find("Face @ (") != std::string::npos);
        CHECK(r_face.out.find("score=") != std::string::npos);
        CHECK(r_face.out.find("%)") != std::string::npos);
        CHECK(r_face.out.find("| crop=(") != std::string::npos);
        CHECK(r_face.out.find("| det=") != std::string::npos);
        CHECK(r_face.out.find("emo=") != std::string::npos);
        CHECK(r_face.out.find("total=") != std::string::npos);
        CHECK(r_face.out.find("Hands detected:") != std::string::npos);

        // Also exercise Valence/Arousal formatting branch via mbf_va_mtl
        std::vector<std::string> va_args = {
            "--cpu",
            "--model", "mbf_va_mtl",
            "--no-reactions",
            "--image", test_jpg.string(),
        };
        if (!has_embedded_models) {
            va_args.push_back("--models-dir");
            va_args.push_back(SMARTCAM_MODELS_DIR);
        }
        const auto r_va = run_binary(bin, va_args);
        CHECK(r_va.exit_code == 0);
        CHECK(r_va.err.empty());
        CHECK(r_va.out.find("Face @ (") != std::string::npos);
        CHECK(r_va.out.find(" V=") != std::string::npos);
        CHECK(r_va.out.find(" A=") != std::string::npos);
        CHECK(r_va.out.find("| crop=(") != std::string::npos);
        CHECK(r_va.out.find("Hands detected:") == std::string::npos);

        // Camera-only auto-frame formatting (no emotion classifier, no hands)
        std::vector<std::string> cam_only_args = {
            "--cpu",
            "--no-emotion",
            "--no-reactions",
            "--image", test_jpg.string(),
        };
        if (!has_embedded_models) {
            cam_only_args.push_back("--models-dir");
            cam_only_args.push_back(SMARTCAM_MODELS_DIR);
        }
        const auto r_cam_only = run_binary(bin, cam_only_args);
        CHECK(r_cam_only.exit_code == 0);
        CHECK(r_cam_only.err.empty());
        CHECK(r_cam_only.out.find("Face @ (") != std::string::npos);
        CHECK(r_cam_only.out.find("| crop=(") != std::string::npos);
        CHECK(r_cam_only.out.find("| det=") != std::string::npos);
        CHECK(r_cam_only.out.find("emo=") == std::string::npos);
        CHECK(r_cam_only.out.find("total=") == std::string::npos);
        CHECK(r_cam_only.out.find("Hands detected:") == std::string::npos);

        // Emotion-only formatting (--no-camera omits crop) + RetinaFace ROI path (is_scrfd_detector == false)
        std::vector<std::string> emo_rf_args = {
            "--cpu",
            "--no-camera",
            "--no-reactions",
            "--face-model", "RetinaFace_mobile320",
            "--image", test_jpg.string(),
        };
        if (!has_embedded_models) {
            emo_rf_args.push_back("--models-dir");
            emo_rf_args.push_back(SMARTCAM_MODELS_DIR);
        }
        const auto r_emo_rf = run_binary(bin, emo_rf_args);
        CHECK(r_emo_rf.exit_code == 0);
        CHECK(r_emo_rf.err.empty());
        CHECK(r_emo_rf.out.find("RetinaFace_mobile320") != std::string::npos);
        CHECK(r_emo_rf.out.find("Face @ (") != std::string::npos);
        CHECK(r_emo_rf.out.find("%)") != std::string::npos);
        CHECK(r_emo_rf.out.find("| crop=(") == std::string::npos);
        CHECK(r_emo_rf.out.find("| det=") != std::string::npos);
        CHECK(r_emo_rf.out.find("emo=") != std::string::npos);
        CHECK(r_emo_rf.out.find("total=") != std::string::npos);
        CHECK(r_emo_rf.out.find("Hands detected:") == std::string::npos);
    }

    // 7c. Subprocess SIGINT & SIGTERM clean exit-0 tests (R04-06)
    {
        const auto test_jpg = std::filesystem::path(SMARTCAM_MODELS_DIR) / "test.jpg";
        CHECK(std::filesystem::exists(test_jpg));

        for (int sig : {SIGINT, SIGTERM}) {
            std::vector<std::string> sig_args = {
                "--cpu",
                "--threads", "1",
                "--face-size", "960",
                "--image", test_jpg.string(),
            };
            if (!has_embedded_models) {
                sig_args.push_back("--models-dir");
                sig_args.push_back(SMARTCAM_MODELS_DIR);
            }
            const auto r_sig = run_binary(
                bin,
                sig_args,
                RunBinaryOptions{.signal_on_trigger = sig, .trigger_substring = "Loaded models :"});
            CHECK(!r_sig.signaled);
            CHECK(r_sig.exit_code == 0);
            CHECK(r_sig.err.empty());
            CHECK(r_sig.out.find("Loaded models :") != std::string::npos);
            CHECK(r_sig.out.find("Hands detected:") == std::string::npos);
        }
    }

    // 8. Model-pair validation (R04-05): dangling .param without .bin triggers fallback to complete RetinaFace pair,
    //    and a dangling RetinaFace .param without .bin must NOT trigger a bogus fallback warning.
    {
        const auto models_src = std::filesystem::path(SMARTCAM_MODELS_DIR);
        const auto rf_param = models_src / "RetinaFace_mobile320.ncnn.param";
        const auto rf_bin = models_src / "RetinaFace_mobile320.ncnn.bin";
        if (std::filesystem::exists(rf_param) && std::filesystem::exists(rf_bin)) {
            const auto partial_dir = tmp_dir / ("smartcam_b04_partial_models_" + tag);
            std::filesystem::create_directories(partial_dir, ec);
            CHECK(!ec);
            {
                // Dangling scrfd_10g_kps.ncnn.param (missing .bin) alongside complete RetinaFace pair
                std::ofstream ofs(partial_dir / "scrfd_10g_kps.ncnn.param");
                ofs << "7767517\n0 0\n";
            }
            std::filesystem::copy_file(rf_param, partial_dir / "RetinaFace_mobile320.ncnn.param",
                                       std::filesystem::copy_options::overwrite_existing, ec);
            CHECK(!ec);
            std::filesystem::copy_file(rf_bin, partial_dir / "RetinaFace_mobile320.ncnn.bin",
                                       std::filesystem::copy_options::overwrite_existing, ec);
            CHECK(!ec);

            const auto r_fb = run_binary(bin, {
                "--cpu",
                "--no-emotion",
                "--no-reactions",
                "--models-dir", partial_dir.string(),
                "--image", valid_jpg.string(),
            });
            CHECK(r_fb.exit_code == 0);
            CHECK(r_fb.err.find("falling back to RetinaFace_mobile320") != std::string::npos);
            CHECK(r_fb.out.find("RetinaFace_mobile320") != std::string::npos);

            // Remove RetinaFace .bin so neither pair is complete: fallback must not trigger
            std::filesystem::remove(partial_dir / "RetinaFace_mobile320.ncnn.bin", ec);
            const auto r_nofb = run_binary(bin, {
                "--cpu",
                "--no-emotion",
                "--no-reactions",
                "--models-dir", partial_dir.string(),
                "--image", valid_jpg.string(),
            });
            CHECK(r_nofb.exit_code == 1);
            CHECK(r_nofb.err.find("falling back to RetinaFace_mobile320") == std::string::npos);

            std::filesystem::remove_all(partial_dir, ec);
        }
    }

    // 8b. Regular-file validation (R04-05): directories named like .ncnn.param/.bin are ignored
    {
        const auto dir_models = tmp_dir / ("smartcam_b04_dir_models_" + tag);
        std::filesystem::create_directories(dir_models / "palm_full.ncnn.param", ec);
        CHECK(!ec);
        std::filesystem::create_directories(dir_models / "palm_full.ncnn.bin", ec);
        CHECK(!ec);
        std::filesystem::create_directories(dir_models / "hand_full.ncnn.param", ec);
        CHECK(!ec);
        std::filesystem::create_directories(dir_models / "hand_full.ncnn.bin", ec);
        CHECK(!ec);

        const auto r_dir_hands = run_binary(bin, {
            "--no-camera",
            "--no-emotion",
            "--reactions",
            "--models-dir", dir_models.string(),
            "--image", valid_jpg.string(),
        });
        CHECK(r_dir_hands.exit_code == 1);
        CHECK(r_dir_hands.err.find("disabling reactions module") != std::string::npos);
        CHECK(r_dir_hands.err.find("No active modules") != std::string::npos);

        const auto models_src = std::filesystem::path(SMARTCAM_MODELS_DIR);
        const auto rf_param = models_src / "RetinaFace_mobile320.ncnn.param";
        const auto rf_bin = models_src / "RetinaFace_mobile320.ncnn.bin";
        if (std::filesystem::exists(rf_param) && std::filesystem::exists(rf_bin)) {
            std::filesystem::create_directories(dir_models / "scrfd_10g_kps.ncnn.param", ec);
            CHECK(!ec);
            std::filesystem::create_directories(dir_models / "scrfd_10g_kps.ncnn.bin", ec);
            CHECK(!ec);
            std::filesystem::copy_file(rf_param, dir_models / "RetinaFace_mobile320.ncnn.param",
                                       std::filesystem::copy_options::overwrite_existing, ec);
            CHECK(!ec);
            std::filesystem::copy_file(rf_bin, dir_models / "RetinaFace_mobile320.ncnn.bin",
                                       std::filesystem::copy_options::overwrite_existing, ec);
            CHECK(!ec);

            const auto r_dir_fb = run_binary(bin, {
                "--cpu",
                "--no-emotion",
                "--no-reactions",
                "--models-dir", dir_models.string(),
                "--image", valid_jpg.string(),
            });
            CHECK(r_dir_fb.exit_code == 0);
            CHECK(r_dir_fb.err.find("falling back to RetinaFace_mobile320") != std::string::npos);
            CHECK(r_dir_fb.out.find("RetinaFace_mobile320") != std::string::npos);
        }

        std::filesystem::remove_all(dir_models, ec);
    }

    // 9. Lazy models_dir resolution (R04-05) + boundary-clamped runtime flags on --image
    {
        const auto isolated_cwd = tmp_dir / ("smartcam_b04_isolated_cwd_" + tag);
        std::filesystem::create_directories(isolated_cwd, ec);
        CHECK(!ec);

        // Zero models enabled succeeds from an isolated cwd with no models/ directory
        const auto r_zero = run_binary(bin, {
            "--camera",
            "--no-auto-frame",
            "--no-emotion",
            "--no-reactions",
            "--image", valid_jpg.string(),
        }, RunBinaryOptions{.cwd = isolated_cwd});
        CHECK(r_zero.exit_code == 0);
        CHECK(r_zero.out.find("Loaded models : none") != std::string::npos);

        // Embedded models load cleanly from .rodata in an isolated cwd with boundary-clamped options
        if (has_embedded_models) {
            const auto r_emb = run_binary(bin, {
                "--cpu",
                "--threshold", "0.2",
                "--hysteresis", "0.5",
                "--reaction-hold-ms", "50",
                "--reaction-cooldown-ms", "99999",
                "--calibrate",
                "--calibrate-ms", "10",
                "--frame-smooth", "0.0",
                "--image", valid_jpg.string(),
            }, RunBinaryOptions{.cwd = isolated_cwd});
            CHECK(r_emb.exit_code == 0);
            CHECK(r_emb.err == "Note: --frame-smooth 0 is outside 0.05..3; using 0.05\n"
                               "Note: --calibrate-ms 10 is outside 200..60000; using 200\n"
                               "Note: --hysteresis 0.5 is outside 0..0.18; using 0.18\n");
            CHECK(r_emb.out.find("Loaded models :") != std::string::npos);
            CHECK(r_emb.out.find("No face detected in ") != std::string::npos);
            CHECK(r_emb.out.find("Hands detected:") != std::string::npos);
        }

        std::filesystem::remove_all(isolated_cwd, ec);
    }

    // 10. --replay runs the live pipeline from a file (a single JPEG is a one-picture clip)
    {
        const auto r_replay = run_binary(bin, {"--replay", valid_jpg.string(), "--fps", "100", "--max-frames", "5",
                                               "--no-emotion", "--no-reactions", "--no-auto-frame", "--port", std::to_string(free_port())});
        CHECK(r_replay.exit_code == 0);
        CHECK(r_replay.out.find("Replay        : 1 frames") != std::string::npos);
        const auto r_background = run_binary(bin, {"--cpu", "--replay", valid_jpg.string(), "--fps", "100", "--max-frames", "5", "--quiet", "--remove-background",
                                                   "--models-dir", SMARTCAM_MODELS_DIR, "--no-emotion", "--no-reactions", "--no-auto-frame", "--port", std::to_string(free_port())});
        CHECK(r_background.exit_code == 0);
        CHECK(r_background.out.find("camera passthrough") == std::string::npos);
        CHECK(r_background.out.find("PP-HumanSeg (ncnn CPU") != std::string::npos);
        CHECK(r_background.out.find("Tip:") == std::string::npos);
        const auto r_missing = run_binary(bin, {"--replay", "/nonexistent/clip.mjpeg", "--no-emotion", "--no-reactions", "--no-auto-frame"});
        CHECK(r_missing.exit_code == 1 && r_missing.err.find("Cannot open replay file") != std::string::npos);
    }

    std::filesystem::remove(valid_jpg, ec);
    std::filesystem::remove_all(empty_models, ec);
    std::filesystem::remove_all(empty_home(), ec);

    std::cout << "All main CLI & orchestration tests passed!\n";
    return 0;
}
