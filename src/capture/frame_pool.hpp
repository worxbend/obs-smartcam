#pragma once

#include "features/frame.hpp"

#include <memory>
#include <mutex>
#include <vector>

namespace ofe {

// Hands out frames that several threads can read without copying. A frame returns to the pool when its
// last user lets go of it, so its large buffer is allocated only once. The pool may go away first.
class FramePool {
public:
    std::shared_ptr<FrameRGB> get() {
        std::unique_ptr<FrameRGB> frame;
        {
            std::lock_guard<std::mutex> lk(free_->mu);
            if (!free_->frames.empty()) {
                frame = std::move(free_->frames.back());
                free_->frames.pop_back();
            }
        }
        if (!frame) frame = std::make_unique<FrameRGB>();
        return {frame.release(), [free = free_](FrameRGB* used) {
                    std::unique_ptr<FrameRGB> back(used);
                    std::lock_guard<std::mutex> lk(free->mu);
                    if (free->frames.size() < free->frames.capacity()) free->frames.push_back(std::move(back));
                }};
    }

private:
    struct FreeList {
        FreeList() { frames.reserve(8); } // more than the pipeline ever holds; adding must not allocate
        std::mutex mu;
        std::vector<std::unique_ptr<FrameRGB>> frames;
    };
    std::shared_ptr<FreeList> free_ = std::make_shared<FreeList>();
};

} // namespace ofe
