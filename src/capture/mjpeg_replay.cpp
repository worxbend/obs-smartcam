#include "capture/mjpeg_replay.hpp"

#include "scoped_fd.hpp"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>

namespace ofe {
namespace {

// Size of the JPEG picture at the start of `d`, or 0 if it is damaged or cut off. Walks the segments,
// because a thumbnail inside one has its own end marker.
size_t jpeg_size(std::span<const uint8_t> d) {
    if (d.size() < 4 || d[0] != 0xFF || d[1] != 0xD8) return 0;
    size_t at = 2;
    while (at + 1 < d.size()) {
        if (d[at] != 0xFF) return 0;
        const uint8_t marker = d[at + 1];
        if (marker == 0xD9) return at + 2;
        if (marker == 0xFF) { // fill byte
            ++at;
            continue;
        }
        if (at + 3 >= d.size()) return 0;
        const size_t length = (static_cast<size_t>(d[at + 2]) << 8) | d[at + 3];
        if (length < 2) return 0;
        at += 2 + length;
        if (marker == 0xDA) { // image data follows, up to a marker that is not a stuffed or restart byte
            while (at + 1 < d.size() && (d[at] != 0xFF || d[at + 1] == 0 || (d[at + 1] >= 0xD0 && d[at + 1] <= 0xD7))) ++at;
        }
    }
    return 0;
}

} // namespace

std::vector<std::pair<size_t, size_t>> split_jpeg_stream(std::span<const uint8_t> data) {
    std::vector<std::pair<size_t, size_t>> frames;
    for (size_t at = 0; at + 1 < data.size();) {
        const size_t size = jpeg_size(data.subspan(at));
        if (size > 0) frames.emplace_back(at, size);
        at += std::max<size_t>(1, size);
    }
    return frames;
}

MjpegReplay::~MjpegReplay() {
    if (map_) ::munmap(map_, map_size_);
}

bool MjpegReplay::open(const std::string& path, int fps, std::string& err) {
    if (map_ || fps <= 0) {
        err = "Replay is already open or has an invalid frame rate";
        return false;
    }
    const ScopedFd fd(::open(path.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC | O_NOCTTY));
    if (!fd.valid()) {
        err = "Cannot open replay file " + path + ": " + std::strerror(errno);
        return false;
    }
    struct stat st{};
    if (::fstat(fd.get(), &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) {
        err = "Replay needs a non-empty regular file: " + path;
        return false;
    }
    void* map = ::mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE | MAP_POPULATE, fd.get(), 0);
    if (map == MAP_FAILED) {
        err = "Cannot read replay file " + path + ": " + std::strerror(errno);
        return false;
    }
    map_ = map;
    map_size_ = static_cast<size_t>(st.st_size);
    frames_ = split_jpeg_stream({static_cast<const uint8_t*>(map_), map_size_});
    if (frames_.empty()) {
        err = "No complete JPEG picture in replay file " + path;
        return false;
    }
    period_ = std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(1.0 / fps));
    start_ = Clock::now();
    return true;
}

std::span<const uint8_t> MjpegReplay::next(int timeout_ms) {
    if (frames_.empty()) return {};
    const Clock::time_point now = Clock::now();
    const Clock::time_point due = start_ + (last_ + 1) * period_;
    if (due > now) {
        const Clock::time_point give_up = now + std::chrono::milliseconds(std::max(0, timeout_ms));
        std::this_thread::sleep_until(std::min(due, give_up));
        if (due > give_up) return {};
    }
    last_ = std::max<int64_t>(last_ + 1, (Clock::now() - start_) / period_);
    return picture(static_cast<size_t>(last_) % frames_.size());
}

} // namespace ofe
