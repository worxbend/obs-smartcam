#pragma once

namespace ofe {

// Makes the next `runs` runs of a model fail, like after a GPU error.
struct ModelFaults {
    template <typename Model>
    static void fail_next_runs(Model& model, int runs) { model.fail_next_runs(runs); }
};

} // namespace ofe
