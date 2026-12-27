#include "capture/capture_health.hpp"
#include "test_macros.hpp"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <limits>

namespace {

using namespace ofe;

static_assert(CaptureHealth::kGrabStallSettleMs == 350);
static_assert(CaptureHealth::kLogErrorThreshold == 4);

// Slow-timeout escalation: no log for errors 1..3, log at #4, 5s log rate limit, reopen at #10
void test_slow_failures() {
    CaptureHealth h;
    CHECK(!h.needs_reopen());
    for (int i = 1; i <= 3; ++i) {
        const auto d = h.classify_grab_failure(0, 50, false);
        CHECK(d.action == GrabFailureAction::Retry);
        CHECK(d.backoff_ms == 0);
        CHECK(!d.should_log);
        CHECK(!d.should_settle);
        CHECK(!h.needs_reopen());
        CHECK(h.consecutive_errors() == i);
        CHECK(h.consecutive_fast_errors() == 0);
    }
    const auto d4 = h.classify_grab_failure(0, CaptureHealth::kFastFailThresholdMs, false);
    CHECK(d4.action == GrabFailureAction::Retry && d4.backoff_ms == 0 && d4.should_log && d4.should_settle);
    CHECK(!h.classify_grab_failure(4999, 50, false).should_log);
    CHECK(h.classify_grab_failure(5000, 50, false).should_log);
    for (int i = 7; i <= 9; ++i) {
        const auto d = h.classify_grab_failure(5100 + i, 20, false);
        CHECK(d.action == GrabFailureAction::Retry && d.backoff_ms == 0 && d.should_settle && !h.needs_reopen());
    }
    const auto d10 = h.classify_grab_failure(10000, 20, false);
    CHECK(d10.action == GrabFailureAction::Reopen && d10.backoff_ms == 0 && d10.should_log && d10.should_settle);
    CHECK(h.needs_reopen());

    // Explicit GrabFailureDecision::should_settle boundaries on fresh instances:
    // elapsed_ms 349 vs 350 on error #1, consecutive_errors 3 vs 4 with short elapsed_ms, and Reopen
    CaptureHealth stall_349;
    const auto d349 = stall_349.classify_grab_failure(100, 349, false);
    CHECK(d349.action == GrabFailureAction::Retry && !d349.should_settle && stall_349.consecutive_errors() == 1);

    CaptureHealth stall_350;
    const auto d350 = stall_350.classify_grab_failure(100, 350, false);
    CHECK(d350.action == GrabFailureAction::Retry && d350.should_settle && stall_350.consecutive_errors() == 1);

    CaptureHealth err_count;
    for (int i = 1; i <= 3; ++i) {
        const auto de = err_count.classify_grab_failure(100 + i * 20, 20, false);
        CHECK(de.action == GrabFailureAction::Retry && !de.should_settle && err_count.consecutive_errors() == i);
    }
    const auto de4 = err_count.classify_grab_failure(200, 20, false);
    CHECK(de4.action == GrabFailureAction::Retry && de4.should_settle && err_count.consecutive_errors() == 4);
}

// Fast-fail backoff (< 5ms): 25ms..225ms ramp, reset fast streak on slow error, reopen at #10
void test_fast_failures() {
    CaptureHealth fast;
    for (int i = 1; i <= 3; ++i) {
        const auto d = fast.classify_grab_failure(1000 + i, i == 1 ? -1 : 4, false);
        CHECK(d.action == GrabFailureAction::Retry);
        CHECK(d.backoff_ms == 25 * i);
        CHECK(d.should_log == (i == 1));
        CHECK(!d.should_settle);
        CHECK(fast.consecutive_fast_errors() == i);
    }
    const auto slow_break = fast.classify_grab_failure(1100, 5, false);
    CHECK(slow_break.action == GrabFailureAction::Retry && slow_break.backoff_ms == 0 && slow_break.should_settle);
    CHECK(fast.consecutive_errors() == 4 && fast.consecutive_fast_errors() == 0);
    for (int i = 5; i <= 9; ++i) {
        const auto d = fast.classify_grab_failure(1200 + i, 0, false);
        CHECK(d.action == GrabFailureAction::Retry);
        CHECK(d.backoff_ms == 25 * (i - 4));
        CHECK(d.should_settle);
        CHECK(!fast.needs_reopen());
    }
    const auto d10 = fast.classify_grab_failure(1300, 0, false);
    CHECK(d10.action == GrabFailureAction::Reopen && d10.should_settle && fast.needs_reopen());
}

// Immediate disconnect + reopen backoff (250/500/750/1000ms) + attempt budget exhaustion
void test_reopen_attempts() {
    CaptureHealth disc;
    const auto dd = disc.classify_grab_failure(100, 0, true);
    CHECK(dd.action == GrabFailureAction::Reopen && dd.should_log && dd.should_settle && disc.needs_reopen());

    const int64_t expected_backoffs[5] = {250, 500, 750, 1000, 1000};
    for (int attempt = 0; attempt < CaptureHealth::kMaxReopenAttempts; ++attempt) {
        const auto plan = disc.plan_reopen(100 + attempt * 100);
        CHECK(plan.action == ReopenAction::Reopen);
        CHECK(plan.backoff_ms == expected_backoffs[std::min(attempt, 4)]);
        CHECK(!disc.record_reopen_failure(150 + attempt * 100));
        CHECK(disc.needs_reopen() && disc.reopen_attempts() == attempt + 1);
    }
    const auto exhausted = disc.plan_reopen(2000);
    CHECK(exhausted.action == ReopenAction::FatalExit && exhausted.backoff_ms == 0);
}

// 30s fatal window triggers FatalExit even with attempts left (including now_ms == 0 start)
void test_fatal_window() {
    CaptureHealth windowed;
    CHECK(windowed.plan_reopen(0).action == ReopenAction::Reopen);
    CHECK(windowed.record_reopen_failure(0));
    const auto before_limit = windowed.plan_reopen(29999);
    CHECK(before_limit.action == ReopenAction::Reopen && before_limit.backoff_ms == 500);
    const auto at_limit = windowed.plan_reopen(30000);
    CHECK(at_limit.action == ReopenAction::FatalExit && at_limit.backoff_ms == 0);
}

// An unplugged camera, where every open fails at once, is retried for the whole window
void test_unplugged_camera() {
    CaptureHealth unplugged;
    int64_t t = 0;
    unplugged.classify_grab_failure(t, 0, true);
    for (auto plan = unplugged.plan_reopen(t); plan.action == ReopenAction::Reopen; plan = unplugged.plan_reopen(t)) {
        t += plan.backoff_ms;
        unplugged.record_reopen_failure(t);
    }
    CHECK(t >= CaptureHealth::kMaxFatalWindowMs && t < CaptureHealth::kMaxFatalWindowMs + 1000);
}

// Reopen-then-fail bounding keeps reopen_attempts & 30s window until record_success()
void test_reopened_without_a_picture() {
    CaptureHealth flap;
    for (int attempt = 0; attempt < CaptureHealth::kMaxReopenAttempts; ++attempt) {
        CHECK(flap.classify_grab_failure(1000 + attempt * 10, 0, true).action ==
              GrabFailureAction::Reopen);
        CHECK(flap.plan_reopen(1000 + attempt * 10).action == ReopenAction::Reopen);
        flap.record_reopen_success();
        CHECK(!flap.needs_reopen());
        CHECK(flap.consecutive_errors() == 0 && flap.consecutive_fast_errors() == 0);
        CHECK(flap.reopen_attempts() == attempt + 1);
    }
    CHECK(flap.classify_grab_failure(2000, 0, true).action == GrabFailureAction::Reopen);
    CHECK(flap.plan_reopen(2000).action == ReopenAction::FatalExit);

    flap.record_success();
    CHECK(!flap.needs_reopen() && flap.consecutive_errors() == 0 &&
          flap.consecutive_fast_errors() == 0 && flap.reopen_attempts() == 0);
    const auto fresh = flap.plan_reopen(2500);
    CHECK(fresh.action == ReopenAction::Reopen && fresh.backoff_ms == 250);
    CHECK(!flap.should_log(2500));
    CHECK(flap.should_log(6000));
}

// Backwards / extreme int64 timestamps do not overflow or trip fatal window prematurely
void test_extreme_timestamps() {
    CaptureHealth extreme;
    CHECK(extreme.plan_reopen(std::numeric_limits<int64_t>::max() - 10).action == ReopenAction::Reopen);
    CHECK(extreme.plan_reopen(std::numeric_limits<int64_t>::min()).action == ReopenAction::Reopen);
    CHECK(extreme.should_log(std::numeric_limits<int64_t>::max() - 10));
    CHECK(!extreme.should_log(std::numeric_limits<int64_t>::min()));
}

} // namespace

int main() {
    test_slow_failures();
    test_fast_failures();
    test_reopen_attempts();
    test_fatal_window();
    test_unplugged_camera();
    test_reopened_without_a_picture();
    test_extreme_timestamps();

    std::cout << "All capture health tests passed!\n";
    return 0;
}
