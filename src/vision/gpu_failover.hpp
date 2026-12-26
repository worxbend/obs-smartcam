#pragma once

#include <cstdio>
#include <functional>
#include <string>
#include <utility>

namespace ofe {

// Moves a model to the CPU when its runs keep failing on the GPU, for example after a driver reset.
// Such a GPU does not recover by itself, so the feature would stay off until a restart.
// Use from one thread at a time while on the GPU; on the CPU, run() only forwards the call.
class GpuFailover {
public:
    static constexpr int kMaxFailures = 15; // in a row
    using LoadOnCpu = std::function<bool(std::string& err)>;

    // Call after every load. `load_on_cpu` replaces the model; pass nullptr if it is already on the CPU.
    void reset(LoadOnCpu load_on_cpu) {
        load_on_cpu_ = std::move(load_on_cpu);
        failures_ = 0;
    }

    // Runs the model and returns whether it worked. After the last tolerated failure, loads it on the
    // CPU and runs it once more.
    template <typename RunFn>
    bool run(const char* feature, RunFn&& run_model) {
        if (!load_on_cpu_) return run_model();
        if (fail_runs_ > 0) {
            --fail_runs_;
        } else if (run_model()) {
            failures_ = 0;
            return true;
        }
        if (++failures_ < kMaxFailures) return false;
        // Tried once. Moved out first, because loading may call reset().
        const LoadOnCpu load_on_cpu = std::exchange(load_on_cpu_, nullptr);
        std::string err;
        if (!load_on_cpu(err)) {
            std::fprintf(stderr, "\nWarning: %s failed on the GPU and could not move to the CPU: %s\n", feature, err.c_str());
            return false;
        }
        std::fprintf(stderr, "\nWarning: %s failed on the GPU; continuing on the CPU\n", feature);
        return run_model();
    }

    // For tests: the next `runs` runs on the GPU fail.
    void fail_next_runs(int runs) { fail_runs_ = runs; }

private:
    LoadOnCpu load_on_cpu_;
    int failures_ = 0;
    int fail_runs_ = 0;
};

} // namespace ofe
