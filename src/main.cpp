#include "app_config.hpp"
#include "app_runtime.hpp"
#include "capture/device_list.hpp"
#include "capture/frame_decode.hpp"
#include "device_select.hpp"
#include "live_session.hpp"
#include "model_loading.hpp"
#include "single_image.hpp"
#include "vision/embedded_models.hpp"

#include <cerrno>
#include <cstddef>
#include <exception>
#include <iostream>
#ifdef __GLIBC__
#include <malloc.h>
#endif
#include <poll.h>
#include <string>
#include <unistd.h>

namespace {

using ofe::stop_requested;

ofe::InputWaitStatus wait_for_stdin_ready() {
    while (!stop_requested()) {
        pollfd pfd{};
        pfd.fd = STDIN_FILENO;
        pfd.events = POLLIN;
        const int pr = ::poll(&pfd, 1, 100);
        if (pr > 0) {
            if ((pfd.revents & POLLNVAL) != 0 ||
                ((pfd.revents & POLLERR) != 0 && (pfd.revents & POLLIN) == 0)) {
                return ofe::InputWaitStatus::Error;
            }
            return ofe::InputWaitStatus::Ready;
        }
        if (pr < 0) {
            if (errno == EINTR) {
                continue;
            }
            return ofe::InputWaitStatus::Error;
        }
    }
    return ofe::InputWaitStatus::Interrupted;
}

bool select_live_device(const ofe::AppConfig& cfg, std::string& chosen_path, std::string& err) {
    ofe::DeviceSelectIO io{
        []() { return ofe::list_video_devices(); },
        []() { return ::isatty(STDIN_FILENO) != 0; },
        []() { return wait_for_stdin_ready(); },
        []() { return stop_requested(); },
        &std::cin,
        &std::cout,
    };
    return ofe::select_device(cfg.device, io, chosen_path, err);
}

// Checks what to read from (--image, --replay or a camera) before the slow loading of the models.
bool prepare_input(const ofe::AppConfig& cfg, ofe::FrameRGB& image, std::string& device_path, std::string& err) {
    if (!cfg.image_path.empty()) {
        return ofe::load_jpeg_file(cfg.image_path, image, err);
    }
    if (!cfg.replay_path.empty()) {
        device_path = cfg.replay_path;
        return true;
    }
    return select_live_device(cfg, device_path, err);
}

} // namespace

int main(int argc, char** argv) {
#ifdef __GLIBC__
    // By default glibc may give the models' working memory back to the kernel after every frame and fault it
    // in again on the next one. Both limits are needed: setting one turns off the automatic choice of the other.
    ::mallopt(M_MMAP_THRESHOLD, 16 * 1024 * 1024);
    ::mallopt(M_TRIM_THRESHOLD, 32 * 1024 * 1024);
#endif
    try {
        const char* const argv0 = (argc > 0 && argv != nullptr) ? argv[0] : nullptr;

        ofe::AppConfig cfg;
        std::string err;
        if (!ofe::parse_cli_args(argc, argv, cfg, err)) {
            std::cerr << "Error: " << err << "\n";
            return 2;
        }

        if (cfg.show_help) {
            ofe::print_cli_help(argv0);
            return 0;
        }
        if (cfg.show_version) {
            std::cout << "obs-smartcam " << SMARTCAM_VERSION;
            const size_t n_emb = ofe::embedded_model_count();
            if (n_emb > 0) {
                std::cout << " (self-contained, " << n_emb << " embedded models)";
            }
            std::cout << "\n";
            return 0;
        }
        if (cfg.list_devices) {
            ofe::print_devices(ofe::list_video_devices());
            return 0;
        }

        for (const std::string& note : ofe::apply_effective_limits(cfg)) {
            std::cerr << "Note: " << note << "\n";
        }

        ofe::install_signal_handlers();

        ofe::FrameRGB image_frame;
        std::string device_path;
        const bool input_ready = prepare_input(cfg, image_frame, device_path, err);
        if (stop_requested()) {
            return 0;
        }
        if (!input_ready) {
            std::cerr << "Error: " << err << "\n";
            return 1;
        }

        ofe::LoadedModels models;
        const bool models_ready = ofe::load_models(cfg, argv0, models, err);
        if (stop_requested()) {
            return 0;
        }
        if (!models_ready) {
            std::cerr << "Error: " << err << "\n";
            return 1;
        }
        ofe::print_loaded_models(models);

        if (!cfg.image_path.empty()) {
            return ofe::run_single_image(cfg, image_frame, models);
        }

        return ofe::run_live_session(cfg, device_path, models);
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
