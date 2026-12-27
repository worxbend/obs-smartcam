#pragma once

namespace ofe {

struct NormalizedBox {
    bool valid = false;
    float x = 0.5f; // normalized [0, 1] center-x
    float y = 0.5f; // normalized [0, 1] center-y
    float w = 0.0f;
    float h = 0.0f;
};

struct CropRect {
    float x = 0.0f; // top-left X in source pixels
    float y = 0.0f; // top-left Y in source pixels
    float w = 0.0f; // width in source pixels
    float h = 0.0f; // height in source pixels
};

} // namespace ofe
