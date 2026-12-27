# libFuzzer targets, see README.md. Each is one harness plus the one source file that it tests, so they
# need neither ncnn nor TurboJPEG.
if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    message(FATAL_ERROR "SMARTCAM_FUZZERS needs Clang; configure with -DCMAKE_CXX_COMPILER=clang++")
endif()

find_package(Threads REQUIRED)

function(smartcam_add_fuzzer name source)
    add_executable(${name} ${name}.cpp "${PROJECT_SOURCE_DIR}/src/${source}")
    target_include_directories(${name} PRIVATE "${PROJECT_SOURCE_DIR}/src")
    target_link_libraries(${name} PRIVATE Threads::Threads)
    target_compile_definitions(${name} PRIVATE _GLIBCXX_ASSERTIONS)
    target_compile_options(${name} PRIVATE -Wall -Wextra -g -fsanitize=fuzzer,address,undefined -fno-sanitize-recover=all)
    target_link_options(${name} PRIVATE -fsanitize=fuzzer,address,undefined)
endfunction()

smartcam_add_fuzzer(http_protocol_fuzz server/http_protocol.cpp)
smartcam_add_fuzzer(mjpeg_replay_fuzz capture/mjpeg_replay.cpp)
