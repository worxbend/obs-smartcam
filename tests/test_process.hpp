#pragma once

#include "test_macros.hpp"

#include <cerrno>
#include <csignal>
#include <cstdlib>
#include <fcntl.h>
#include <filesystem>
#include <poll.h>
#include <string>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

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
inline const std::string& empty_home() {
    static const std::string dir = [] {
        std::string tmpl = (std::filesystem::temp_directory_path() / "smartcam_home_XXXXXX").string();
        CHECK(::mkdtemp(tmpl.data()) != nullptr);
        return tmpl;
    }();
    return dir;
}

// A program that runs next to the test. It dies with the test, so a failed CHECK leaves nothing behind.
class Process {
public:
    Process(const std::string& bin_path, const std::vector<std::string>& args, const std::filesystem::path& cwd = {}) {
        int out_pipe[2] = {-1, -1};
        int err_pipe[2] = {-1, -1};
        CHECK(::pipe2(out_pipe, O_CLOEXEC) == 0);
        CHECK(::pipe2(err_pipe, O_CLOEXEC) == 0);
        // Nobody reads before finish(), so there must be room for all output of a test until then.
        (void)::fcntl(out_pipe[1], F_SETPIPE_SZ, 1 << 20);
        const std::string& home = empty_home();

        pid_ = ::fork();
        CHECK(pid_ >= 0);

        if (pid_ == 0) {
            ::prctl(PR_SET_PDEATHSIG, SIGKILL);
            ::dup2(out_pipe[1], STDOUT_FILENO);
            ::dup2(err_pipe[1], STDERR_FILENO);
            if (!cwd.empty() && ::chdir(cwd.c_str()) != 0) {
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
        out_fd_ = out_pipe[0];
        err_fd_ = err_pipe[0];
    }

    Process(const Process&) = delete;
    Process& operator=(const Process&) = delete;

    void send_signal(int sig) { CHECK(::kill(pid_, sig) == 0); }

    // Reads all output until the program ends. Call once.
    // With `signal_on_trigger`, sends that signal as soon as stdout contains `trigger_substring`.
    CmdResult finish(int signal_on_trigger = 0, const std::string& trigger_substring = {}) {
        CmdResult res;
        bool signal_sent = false;
        pollfd pfds[2] = {
            {out_fd_, POLLIN, 0},
            {err_fd_, POLLIN, 0},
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
                        if (i == 0 && signal_on_trigger != 0 && !signal_sent &&
                            res.out.find(trigger_substring) != std::string::npos) {
                            send_signal(signal_on_trigger);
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
        while (::waitpid(pid_, &status, 0) < 0 && errno == EINTR) {}
        if (WIFEXITED(status)) {
            res.exit_code = WEXITSTATUS(status);
        } else if (WIFSIGNALED(status)) {
            res.signaled = true;
            res.term_sig = WTERMSIG(status);
        }
        if (signal_on_trigger != 0) {
            CHECK(signal_sent);
        }
        return res;
    }

private:
    pid_t pid_ = -1;
    int out_fd_ = -1;
    int err_fd_ = -1;
};

inline CmdResult run_binary(const std::string& bin_path,
                            const std::vector<std::string>& args,
                            const RunBinaryOptions& opts = {}) {
    return Process(bin_path, args, opts.cwd).finish(opts.signal_on_trigger, opts.trigger_substring);
}
