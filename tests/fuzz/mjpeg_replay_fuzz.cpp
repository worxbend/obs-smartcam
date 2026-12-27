// Any bytes may be in an MJPEG file: the pictures found must be in order, apart and inside the file.
#include "capture/mjpeg_replay.hpp"
#include "require.hpp"

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    size_t free_from = 0;
    for (const auto& [start, length] : ofe::split_jpeg_stream({data, size})) {
        REQUIRE(start >= free_from && start <= size);
        REQUIRE(length >= 4 && length <= size - start);
        REQUIRE(data[start] == 0xFF && data[start + 1] == 0xD8);
        REQUIRE(data[start + length - 2] == 0xFF && data[start + length - 1] == 0xD9);
        free_from = start + length;
    }
    return 0;
}
