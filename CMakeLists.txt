cmake_minimum_required(VERSION 3.20)
if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()
project(obs-smartcam VERSION 0.6.0 LANGUAGES C CXX ASM)

# Releases pass SMARTCAM_VERSION; any other build is a development build of the next release.
if(NOT DEFINED SMARTCAM_VERSION OR SMARTCAM_VERSION STREQUAL "")
    set(SMARTCAM_VERSION "${PROJECT_VERSION}-dev")
endif()

option(SMARTCAM_EMBED_MODELS "Embed ncnn AI models directly in .rodata for a single self-contained binary" ON)
option(SMARTCAM_STATIC_TURBOJPEG "Statically link libturbojpeg.a when available for a self-contained binary" ON)
option(SMARTCAM_REQUIRE_STATIC_TURBOJPEG "Fail configure if SMARTCAM_STATIC_TURBOJPEG=ON and libturbojpeg.a is not found" OFF)
option(SMARTCAM_SANITIZERS "Enable ASan+UBSan on obs-smartcam libraries, executable, and test targets" OFF)
option(SMARTCAM_TSAN "Enable ThreadSanitizer on obs-smartcam libraries, executable, and test targets" OFF)
option(SMARTCAM_COVERAGE "Count which lines of obs-smartcam the tests run (gcov)" OFF)
option(SMARTCAM_FUZZERS "Build only the libFuzzer targets in tests/fuzz (needs Clang)" OFF)
option(SMARTCAM_REQUIRE_NODE "Fail configure if Node.js, which runs the web page tests, is not found" OFF)

if(SMARTCAM_SANITIZERS AND SMARTCAM_TSAN)
    message(FATAL_ERROR "SMARTCAM_SANITIZERS and SMARTCAM_TSAN are mutually exclusive; enable only one at a time")
endif()
if(SMARTCAM_COVERAGE AND (SMARTCAM_SANITIZERS OR SMARTCAM_TSAN))
    message(FATAL_ERROR "SMARTCAM_COVERAGE cannot be combined with SMARTCAM_SANITIZERS or SMARTCAM_TSAN")
endif()

if(SMARTCAM_REQUIRE_STATIC_TURBOJPEG AND NOT SMARTCAM_STATIC_TURBOJPEG)
    message(FATAL_ERROR "SMARTCAM_REQUIRE_STATIC_TURBOJPEG=ON requires SMARTCAM_STATIC_TURBOJPEG=ON")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(CheckCXXCompilerFlag)
include(CheckPIESupported)
check_pie_supported()
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

if(SMARTCAM_FUZZERS)
    add_subdirectory(tests/fuzz)
    return()
endif()

find_package(Threads REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(TURBOJPEG REQUIRED IMPORTED_TARGET libturbojpeg)

# Resolve static libturbojpeg.a when enabled so the binary has zero non-glibc shared deps.
set(SMARTCAM_TURBOJPEG_TARGET PkgConfig::TURBOJPEG)
if(SMARTCAM_STATIC_TURBOJPEG)
    set(_turbojpeg_hints)
    if(TURBOJPEG_LIBDIR)
        list(APPEND _turbojpeg_hints "${TURBOJPEG_LIBDIR}")
    endif()
    if(TURBOJPEG_LIBRARY_DIRS)
        list(APPEND _turbojpeg_hints ${TURBOJPEG_LIBRARY_DIRS})
    endif()
    if(CMAKE_LIBRARY_ARCHITECTURE)
        list(APPEND _turbojpeg_hints "/usr/lib/${CMAKE_LIBRARY_ARCHITECTURE}")
    endif()
    find_library(TURBOJPEG_STATIC_LIB
        NAMES libturbojpeg.a
        HINTS ${_turbojpeg_hints}
    )
    if(TURBOJPEG_STATIC_LIB)
        set(SMARTCAM_TURBOJPEG_INCLUDE_DIRS "${TURBOJPEG_INCLUDE_DIRS}")
        if(NOT SMARTCAM_TURBOJPEG_INCLUDE_DIRS AND TURBOJPEG_INCLUDEDIR)
            set(SMARTCAM_TURBOJPEG_INCLUDE_DIRS "${TURBOJPEG_INCLUDEDIR}")
        endif()
        add_library(smartcam_turbojpeg STATIC IMPORTED)
        set_target_properties(smartcam_turbojpeg PROPERTIES
            IMPORTED_LOCATION "${TURBOJPEG_STATIC_LIB}"
        )
        if(SMARTCAM_TURBOJPEG_INCLUDE_DIRS)
            set_target_properties(smartcam_turbojpeg PROPERTIES
                INTERFACE_INCLUDE_DIRECTORIES "${SMARTCAM_TURBOJPEG_INCLUDE_DIRS}"
            )
        endif()
        set(SMARTCAM_TURBOJPEG_TARGET smartcam_turbojpeg)
        message(STATUS "obs-smartcam: statically linking ${TURBOJPEG_STATIC_LIB}")
    elseif(SMARTCAM_REQUIRE_STATIC_TURBOJPEG)
        message(FATAL_ERROR "obs-smartcam: SMARTCAM_REQUIRE_STATIC_TURBOJPEG=ON, but libturbojpeg.a was not found")
    else()
        message(WARNING "obs-smartcam: libturbojpeg.a not found; falling back to dynamic libturbojpeg")
    endif()
endif()

# Configure static ncnn with Vulkan GPU compute (runtime libvulkan.so.1 via simplevk)
# and built-in pthread OpenMP (NCNN_SIMPLEOMP) to eliminate libgomp.so.1 dependency.
set(NCNN_VULKAN ON CACHE BOOL "" FORCE)
set(NCNN_SIMPLEVK ON CACHE BOOL "" FORCE)
set(NCNN_SIMPLEOMP ON CACHE BOOL "" FORCE)
set(NCNN_SYSTEM_GLSLANG OFF CACHE BOOL "" FORCE)
set(NCNN_SHARED_LIB OFF CACHE BOOL "" FORCE)
set(NCNN_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(NCNN_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(NCNN_BUILD_BENCHMARK OFF CACHE BOOL "" FORCE)
set(NCNN_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(NCNN_PYTHON OFF CACHE BOOL "" FORCE)
set(NCNN_DISABLE_RTTI OFF CACHE BOOL "" FORCE)
set(ENABLE_RTTI ON CACHE BOOL "" FORCE)
set(NCNN_DISABLE_EXCEPTION OFF CACHE BOOL "" FORCE)
set(NCNN_INSTALL_SDK OFF CACHE BOOL "" FORCE)
set(GLSLANG_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ncnn/CMakeLists.txt")
    add_subdirectory(third_party/ncnn EXCLUDE_FROM_ALL)
else()
    include(FetchContent)
    set(_ncnn_fetch_args)
    if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.28")
        list(APPEND _ncnn_fetch_args EXCLUDE_FROM_ALL)
    endif()
    FetchContent_Declare(
        ncnn
        URL https://github.com/Tencent/ncnn/releases/download/20261020/ncnn-20261020-full-source.zip
        URL_HASH SHA256=699d9acc67489eee0993a551ca1ebc247bbf0f4e33babe1dec810e6a9a52b988
        ${_ncnn_fetch_args}
    )
    FetchContent_MakeAvailable(ncnn)
endif()

# Applies to every target from here on, so not to ncnn. Little optimisation keeps the lines apart.
if(SMARTCAM_COVERAGE)
    add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:-O1;--coverage;-fprofile-update=atomic>")
    add_link_options(--coverage)
endif()

include(cmake/embed_models.cmake)
include(cmake/embed_web.cmake)

set(SMARTCAM_CXX_WARN_FLAGS
    "$<$<COMPILE_LANGUAGE:CXX>:-Wall>"
    "$<$<COMPILE_LANGUAGE:CXX>:-Wextra>"
    "$<$<COMPILE_LANGUAGE:CXX>:-Wpedantic>"
    "$<$<COMPILE_LANGUAGE:CXX>:-Wformat-security>"
)

# Ubuntu's GCC turns most of these on by itself, other compilers do not. _FORTIFY_SOURCE needs an
# optimised build; level 3 falls back to 2 with older compilers.
set(SMARTCAM_HARDENING_FLAGS
    "$<$<COMPILE_LANGUAGE:CXX>:-fstack-protector-strong>"
    "$<$<COMPILE_LANGUAGE:CXX>:-fstack-clash-protection>"
    "$<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Release,RelWithDebInfo,MinSizeRel>>:-U_FORTIFY_SOURCE>"
    "$<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Release,RelWithDebInfo,MinSizeRel>>:-D_FORTIFY_SOURCE=3>"
)
# arm64 only: signs return addresses. Older CPUs ignore the extra instructions.
check_cxx_compiler_flag("-mbranch-protection=standard" SMARTCAM_HAS_BRANCH_PROTECTION)
if(SMARTCAM_HAS_BRANCH_PROTECTION)
    list(APPEND SMARTCAM_HARDENING_FLAGS "$<$<COMPILE_LANGUAGE:CXX>:-mbranch-protection=standard>")
endif()

# Ubuntu's GCC turns _FORTIFY_SOURCE on by itself. It replaces calls like poll() with checked versions,
# which the sanitizers and the fake camera of the tests do not see.
set(SMARTCAM_SAN_COMPILE_FLAGS
    "$<$<COMPILE_LANGUAGE:CXX>:-U_FORTIFY_SOURCE>"
    "$<$<COMPILE_LANGUAGE:CXX>:-fsanitize=address,undefined>"
    "$<$<COMPILE_LANGUAGE:CXX>:-fno-omit-frame-pointer>"
    "$<$<COMPILE_LANGUAGE:CXX>:-fno-sanitize-recover=all>"
    "$<$<COMPILE_LANGUAGE:CXX>:-g1>"
    "$<$<COMPILE_LANGUAGE:CXX>:-D_GLIBCXX_ASSERTIONS>"
)
if(SMARTCAM_SANITIZERS)
    check_cxx_compiler_flag("-fsanitize=float-divide-by-zero" SMARTCAM_HAS_FLOAT_DIV_ZERO_SAN)
    if(SMARTCAM_HAS_FLOAT_DIV_ZERO_SAN)
        list(APPEND SMARTCAM_SAN_COMPILE_FLAGS
            "$<$<COMPILE_LANGUAGE:CXX>:-fsanitize=float-divide-by-zero>"
        )
    endif()
endif()

set(SMARTCAM_SAN_LINK_FLAGS
    -fsanitize=address,undefined
)

set(SMARTCAM_TSAN_COMPILE_FLAGS
    "$<$<COMPILE_LANGUAGE:CXX>:-U_FORTIFY_SOURCE>"
    "$<$<COMPILE_LANGUAGE:CXX>:-fsanitize=thread>"
    "$<$<COMPILE_LANGUAGE:CXX>:-fno-omit-frame-pointer>"
    "$<$<COMPILE_LANGUAGE:CXX>:-fno-sanitize-recover=all>"
    "$<$<COMPILE_LANGUAGE:CXX>:-g1>"
    "$<$<COMPILE_LANGUAGE:CXX>:-D_GLIBCXX_ASSERTIONS>"
)

set(SMARTCAM_TSAN_LINK_FLAGS
    -fsanitize=thread
)

add_library(obs_smartcam_core STATIC
    src/app_config.cpp
    src/features/auto_framer.cpp
    src/features/background.cpp
    src/features/emotion_session.cpp
    src/features/emotion_trigger.cpp
    src/features/frame_motion.cpp
    src/features/gesture_reactions.cpp
    src/features/image_resize.cpp
    src/features/sharpen.cpp
    src/overlay/flat_art.cpp
    src/overlay/flat_face.cpp
    src/overlay/flat_reaction.cpp
    src/overlay/overlay_renderer.cpp
    src/overlay/watermark.cpp
    src/server/http_protocol.cpp
    src/server/mjpeg_channel.cpp
    src/server/obs_server.cpp
    src/server/socket_io.cpp
    src/server/sse_channel.cpp
    src/server/svg_file_writer.cpp
)
smartcam_embed_web_pages(obs_smartcam_core)
# These files read data from the network: an index out of range stops the program instead of
# reading or writing past the end.
set_source_files_properties(
    src/server/http_protocol.cpp
    src/server/mjpeg_channel.cpp
    src/server/obs_server.cpp
    src/server/socket_io.cpp
    src/server/sse_channel.cpp
    PROPERTIES COMPILE_DEFINITIONS _GLIBCXX_ASSERTIONS
)
target_include_directories(obs_smartcam_core PUBLIC src)
target_link_libraries(obs_smartcam_core PUBLIC Threads::Threads)
target_compile_options(obs_smartcam_core PRIVATE ${SMARTCAM_CXX_WARN_FLAGS})

add_library(obs_smartcam_capture STATIC
    src/capture/device_list.cpp
    src/capture/frame_decode.cpp
    src/capture/v4l2_camera.cpp
    src/capture/mjpeg_replay.cpp
    src/capture/jpeg_encoder.cpp
    src/capture/video_worker.cpp
    src/capture/virtual_camera.cpp
)
target_include_directories(obs_smartcam_capture PUBLIC src)
target_link_libraries(obs_smartcam_capture PUBLIC obs_smartcam_core Threads::Threads PRIVATE ${SMARTCAM_TURBOJPEG_TARGET})
target_compile_options(obs_smartcam_capture PRIVATE ${SMARTCAM_CXX_WARN_FLAGS})

add_library(obs_smartcam_vision STATIC
    src/vision/face_detector.cpp
    src/vision/hand_detector.cpp
    src/vision/emotion.cpp
    src/vision/background_remover.cpp
    src/vision/frame_sharpener.cpp
    src/vision/ncnn_loader.cpp
)
target_include_directories(obs_smartcam_vision PUBLIC src)
target_link_libraries(obs_smartcam_vision PUBLIC obs_smartcam_core ncnn Threads::Threads)
target_compile_options(obs_smartcam_vision PRIVATE ${SMARTCAM_CXX_WARN_FLAGS})

# Everything of the application except main(), so that tests can link it.
add_library(obs_smartcam_app STATIC
    src/app_runtime.cpp
    src/device_select.cpp
    src/live_session.cpp
    src/model_loading.cpp
    src/models_dir.cpp
    src/session_console.cpp
    src/single_image.cpp
)
target_include_directories(obs_smartcam_app PUBLIC src)
target_link_libraries(obs_smartcam_app PUBLIC obs_smartcam_core obs_smartcam_capture obs_smartcam_vision Threads::Threads)
target_compile_options(obs_smartcam_app PRIVATE ${SMARTCAM_CXX_WARN_FLAGS})

add_executable(obs-smartcam src/main.cpp)
smartcam_configure_embedded_models(obs-smartcam)
target_include_directories(obs-smartcam PRIVATE src)
target_link_libraries(obs-smartcam PRIVATE obs_smartcam_app)
target_link_options(obs-smartcam PRIVATE
    -Wl,--as-needed
    -Wl,-z,relro,-z,now
    -Wl,-z,noexecstack
)
if(NOT SMARTCAM_SANITIZERS AND NOT SMARTCAM_TSAN)
    target_link_options(obs-smartcam PRIVATE
        -static-libstdc++
        -static-libgcc
    )
endif()
target_compile_definitions(obs-smartcam PRIVATE SMARTCAM_VERSION="${SMARTCAM_VERSION}")
target_compile_options(obs-smartcam PRIVATE ${SMARTCAM_CXX_WARN_FLAGS})

if(NOT SMARTCAM_SANITIZERS AND NOT SMARTCAM_TSAN AND NOT SMARTCAM_COVERAGE)
    foreach(_hardened IN ITEMS obs_smartcam_core obs_smartcam_capture obs_smartcam_vision obs_smartcam_app obs-smartcam)
        target_compile_options(${_hardened} PRIVATE ${SMARTCAM_HARDENING_FLAGS})
    endforeach()
endif()

if(SMARTCAM_SANITIZERS OR SMARTCAM_TSAN)
    if(SMARTCAM_SANITIZERS)
        set(_active_san_compile_flags ${SMARTCAM_SAN_COMPILE_FLAGS})
        set(_active_san_link_flags ${SMARTCAM_SAN_LINK_FLAGS})
    else()
        set(_active_san_compile_flags ${SMARTCAM_TSAN_COMPILE_FLAGS})
        set(_active_san_link_flags ${SMARTCAM_TSAN_LINK_FLAGS})
    endif()
    foreach(_san_lib IN ITEMS
        obs_smartcam_core
        obs_smartcam_capture
        obs_smartcam_vision
        obs_smartcam_app
    )
        target_compile_options(${_san_lib} PRIVATE ${_active_san_compile_flags})
        target_link_options(${_san_lib} INTERFACE ${_active_san_link_flags})
    endforeach()
    target_compile_options(obs-smartcam PRIVATE ${_active_san_compile_flags})
    target_link_options(obs-smartcam PRIVATE ${_active_san_link_flags})
endif()

add_custom_target(tsan_safe_tests)

function(smartcam_add_test name)
    cmake_parse_arguments(ARG "" "" "SOURCES;LIBS;DEFS;ARGS;DEPENDS;LABELS" ${ARGN})
    if(NOT ARG_SOURCES)
        set(ARG_SOURCES "tests/${name}.cpp")
    endif()
    add_executable(${name} ${ARG_SOURCES})
    target_include_directories(${name} PRIVATE src)
    if(ARG_LIBS)
        target_link_libraries(${name} PRIVATE ${ARG_LIBS})
    endif()
    if(ARG_DEFS)
        target_compile_definitions(${name} PRIVATE ${ARG_DEFS})
    endif()
    target_compile_options(${name} PRIVATE ${SMARTCAM_CXX_WARN_FLAGS})
    if(ARG_DEPENDS)
        add_dependencies(${name} ${ARG_DEPENDS})
    endif()
    if(SMARTCAM_SANITIZERS)
        target_compile_options(${name} PRIVATE ${SMARTCAM_SAN_COMPILE_FLAGS})
        target_link_options(${name} PRIVATE ${SMARTCAM_SAN_LINK_FLAGS})
    elseif(SMARTCAM_TSAN)
        target_compile_options(${name} PRIVATE ${SMARTCAM_TSAN_COMPILE_FLAGS})
        target_link_options(${name} PRIVATE ${SMARTCAM_TSAN_LINK_FLAGS})
    endif()
    add_test(NAME ${name} COMMAND ${name} ${ARG_ARGS})
    if(SMARTCAM_SANITIZERS)
        set_tests_properties(${name} PROPERTIES
            TIMEOUT 180
            ENVIRONMENT "ASAN_OPTIONS=detect_leaks=1:halt_on_error=1:abort_on_error=1:detect_stack_use_after_return=1:strict_string_checks=1;UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1"
        )
    elseif(SMARTCAM_TSAN)
        set_tests_properties(${name} PROPERTIES
            TIMEOUT 180
            ENVIRONMENT "TSAN_OPTIONS=halt_on_error=1:second_deadlock_stack=1"
        )
    else()
        set_tests_properties(${name} PROPERTIES
            TIMEOUT 90
        )
    endif()
    if(ARG_LABELS)
        set_tests_properties(${name} PROPERTIES LABELS "${ARG_LABELS}")
    endif()
    if("tsan_safe" IN_LIST ARG_LABELS)
        add_dependencies(tsan_safe_tests ${name})
    endif()
endfunction()

# For tests that use tests/fake_v4l2.cpp
set(SMARTCAM_FAKE_V4L2_LINK_FLAGS -Wl,--wrap=ioctl,--wrap=mmap,--wrap=poll)

enable_testing()
smartcam_add_test(trigger_test
    LIBS obs_smartcam_core
    LABELS core tsan_safe
)
smartcam_add_test(auto_framer_test
    LIBS obs_smartcam_core
    LABELS core tsan_safe
)
smartcam_add_test(image_ops_test
    LIBS obs_smartcam_core
    LABELS core tsan_safe
)
smartcam_add_test(capture_health_test
    LIBS obs_smartcam_capture
    LABELS capture tsan_safe
)
smartcam_add_test(virtual_camera_test
    LIBS obs_smartcam_core obs_smartcam_capture
    LABELS capture tsan_safe
)
smartcam_add_test(overlay_test
    LIBS obs_smartcam_core
    LABELS core tsan_safe
)
smartcam_add_test(analysis_worker_test
    LIBS obs_smartcam_core
    LABELS core tsan_safe
)
smartcam_add_test(reactions_test
    LIBS obs_smartcam_core
    LABELS core tsan_safe
)
smartcam_add_test(jpeg_test
    LIBS obs_smartcam_core obs_smartcam_capture
    LABELS capture tsan_safe
)
smartcam_add_test(replay_test
    LIBS obs_smartcam_core obs_smartcam_capture
    LABELS capture tsan_safe
)
smartcam_add_test(video_worker_test
    LIBS obs_smartcam_core obs_smartcam_capture
    LABELS capture tsan_safe
)
smartcam_add_test(v4l2_camera_test
    SOURCES tests/v4l2_camera_test.cpp tests/fake_v4l2.cpp
    LIBS obs_smartcam_capture
    LABELS capture tsan_safe
)
target_link_options(v4l2_camera_test PRIVATE ${SMARTCAM_FAKE_V4L2_LINK_FLAGS})
smartcam_add_test(live_session_test
    SOURCES tests/live_session_test.cpp tests/fake_v4l2.cpp
    LIBS obs_smartcam_app
    LABELS capture server tsan_safe
)
target_link_options(live_session_test PRIVATE ${SMARTCAM_FAKE_V4L2_LINK_FLAGS})
smartcam_add_test(main_cli_test
    LIBS obs_smartcam_app
    DEFS SMARTCAM_MODELS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/models"
    DEPENDS obs-smartcam
    ARGS $<TARGET_FILE:obs-smartcam>
    LABELS cli
)
smartcam_add_test(live_app_test
    LIBS obs_smartcam_capture
    DEFS SMARTCAM_MODELS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/models"
    DEPENDS obs-smartcam
    ARGS $<TARGET_FILE:obs-smartcam>
    LABELS cli server vision tsan_safe
)
smartcam_add_test(server_unit_test
    LIBS obs_smartcam_core
    LABELS server unit tsan_safe
)
smartcam_add_test(obs_server_test
    LIBS obs_smartcam_core
    LABELS server tsan_safe
)
smartcam_add_test(app_config_test
    LIBS obs_smartcam_core
    LABELS core cli tsan_safe
)
smartcam_add_test(detect_util_test
    LABELS vision unit
)
smartcam_add_test(vision_test
    LIBS obs_smartcam_capture obs_smartcam_vision
    DEFS SMARTCAM_MODELS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/models"
    LABELS vision
)

# The tests of the overlay pages run in Node.js.
if(SMARTCAM_REQUIRE_NODE)
    find_program(SMARTCAM_NODE NAMES node nodejs REQUIRED)
else()
    find_program(SMARTCAM_NODE NAMES node nodejs)
endif()
if(SMARTCAM_NODE)
    add_executable(art_dump tests/art_dump.cpp)
    target_link_libraries(art_dump PRIVATE obs_smartcam_core)
    target_compile_options(art_dump PRIVATE ${SMARTCAM_CXX_WARN_FLAGS})
    add_test(NAME art_parity
        COMMAND "${SMARTCAM_NODE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/web/art_parity.mjs" $<TARGET_FILE:art_dump>
    )
    add_test(NAME web_pages_test COMMAND "${SMARTCAM_NODE}" --test "${CMAKE_CURRENT_SOURCE_DIR}/tests/web/pages.test.mjs")
    add_test(NAME watermark_place COMMAND "${SMARTCAM_NODE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/web/watermark_place.mjs")
    set_tests_properties(art_parity web_pages_test watermark_place PROPERTIES TIMEOUT 180 LABELS web)
else()
    message(STATUS "obs-smartcam: Node.js not found; the web page tests are left out")
endif()
