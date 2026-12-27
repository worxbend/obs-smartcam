#include "vision/analysis_worker.hpp"
#include "capture/frame_pool.hpp"
#include "shared_frame.hpp"
#include "test_macros.hpp"
#include "wait_for.hpp"

#include <atomic>
#include <chrono>
#include <stdexcept>

using namespace ofe;

namespace {

std::shared_ptr<const FrameRGB> make_frame(uint8_t v) {
    return shared_frame(std::vector<uint8_t>(48, v), 4, 4);
}

} // namespace

int main() {
    // A frame is reused once nobody holds it, and not before.
    {
        std::shared_ptr<const FrameRGB> kept;
        {
            FramePool pool;
            std::shared_ptr<FrameRGB> first = pool.get();
            const FrameRGB* address = first.get();
            kept = first;
            first.reset();
            CHECK(pool.get().get() != address);
            kept.reset();
            const auto a = pool.get(), b = pool.get();
            CHECK(a.get() == address || b.get() == address);
            kept = a;
        }
        kept.reset(); // outlives the pool
    }

    std::atomic<bool> gate{false};
    std::atomic<bool> fail{false};
    std::atomic<int> runs{0};
    AnalysisWorker w([&](const FrameRGB& frame, const AnalysisRequest& req) {
        while (!gate) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        ++runs;
        if (fail) throw std::runtime_error("test failure");
        AnalysisResult r;
        r.emotion_ms = frame.data[0]; // proves which frame was analyzed
        if (req.hands) r.hands.emplace();
        return r;
    });

    // Busy: not ready, caller never blocks, and a second submit cannot replace the frame in use.
    CHECK(w.ready(0));
    std::shared_ptr<const FrameRGB> frame = make_frame(7);
    w.submit(frame, {std::nullopt, true}, 0);
    frame = make_frame(9); // the worker keeps the first one alive
    CHECK(!w.ready(1000) && !w.take_result());
    w.submit(frame, {}, 1000);
    gate = true;
    CHECK(wait_for([&] { return runs == 1; }));
    std::optional<AnalysisResult> r;
    CHECK(wait_for([&] { r = w.take_result(); return r.has_value(); }));
    CHECK(r->emotion_ms == 7.0 && r->hands && !r->emotion);
    CHECK(!w.take_result());

    // Rate cap.
    CHECK(!w.ready(AnalysisWorker::kMinIntervalMs - 1));
    CHECK(w.ready(AnalysisWorker::kMinIntervalMs));

    // An in-flight result is dropped by discard(), and the worker is usable afterwards.
    gate = false;
    w.submit(frame, {}, 100);
    w.discard();
    gate = true;
    CHECK(wait_for([&] { return w.ready(1000); }));
    CHECK(runs == 2 && !w.take_result());

    // A throwing model loses one frame, not the session.
    fail = true;
    w.submit(frame, {}, 1000);
    CHECK(wait_for([&] { return w.ready(2000); }));
    CHECK(!w.take_result());
    fail = false;
    w.submit(frame, {}, 2000);
    CHECK(wait_for([&] { return w.take_result().has_value(); }));

    // Destruction while a job is running joins cleanly.
    w.submit(frame, {}, 3000);
    std::cout << "All analysis worker tests passed!\n";
    return 0;
}
