#pragma once

#include <chrono>
#include <thread>

// The limit is only reached when something is broken, so it is generous for loaded machines.
template <typename Pred>
bool wait_for(Pred&& pred, std::chrono::milliseconds limit = std::chrono::seconds(10)) {
    const auto deadline = std::chrono::steady_clock::now() + limit;
    // Evaluated once per attempt: some predicates consume the result.
    while (!pred()) {
        if (std::chrono::steady_clock::now() >= deadline) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    return true;
}
