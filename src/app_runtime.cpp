#include "app_runtime.hpp"

#include <atomic>
#include <csignal>

namespace ofe {
namespace {

static_assert(std::atomic<bool>::is_always_lock_free,
              "std::atomic<bool> must be always lock-free for async-signal-safe signal handling");
std::atomic<bool> g_stop{false};

void signal_handler(int) {
    g_stop.store(true, std::memory_order_relaxed);
}

} // namespace

bool stop_requested() {
    return g_stop.load(std::memory_order_relaxed);
}

void install_signal_handlers() {
    struct sigaction sa{};
    sa.sa_handler = signal_handler;
    sigemptyset(&sa.sa_mask);
    // Omit SA_RESTART so blocking stdin/poll calls return promptly on SIGINT/SIGTERM.
    sa.sa_flags = 0;
    ::sigaction(SIGINT, &sa, nullptr);
    ::sigaction(SIGTERM, &sa, nullptr);
}

bool is_scrfd_detector(const ofe::FaceDetector& detector) {
    return detector.kind() != FaceModelKind::RetinaFace320;
}

} // namespace ofe
