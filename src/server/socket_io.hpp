#pragma once

#include "scoped_fd.hpp"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <exception>
#include <string_view>
#include <sys/uio.h>

namespace ofe {

inline constexpr auto kSocketSendTimeout = std::chrono::milliseconds(2000);

enum class PollWaitStatus {
    Ready,
    Retry,
    ClosedOrError,
    CancelledOrTimeout,
};

struct SendContext {
    int wake_fd = -1;
    const std::atomic<bool>& running;
    std::chrono::steady_clock::time_point deadline;
};

PollWaitStatus wait_fd_until(int fd, short events, const SendContext& ctx);
bool send_iov_all_until(int fd, iovec* iov, size_t iov_count, const SendContext& ctx);
bool send_all_until(int fd, std::string_view payload, const SendContext& ctx);
bool send_all_cancellable(int fd, std::string_view payload,
                          int wake_fd, const std::atomic<bool>& running,
                          std::chrono::milliseconds timeout = kSocketSendTimeout);
void graceful_close_http_socket(int fd, const std::atomic<bool>& running);
bool peer_disconnected(int fd);
// For exceptions that end a request but must not end the process. Logs only the first one, so that
// clients cannot flood the log.
void log_first_request_error(const std::exception& e) noexcept;

} // namespace ofe
