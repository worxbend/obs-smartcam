#pragma once

#include "features/gesture_reactions.hpp"
#include "overlay/flat_art.hpp"

#include <cstdint>

namespace ofe {

int64_t reaction_duration_ms(ReactionKind kind);

// Shapes of a gesture reaction `t` seconds after it fired, for a picture 100 units tall and `width`
// units wide. The same arguments always give the same shapes. (anchor_x, anchor_y) is the hand
// position, 0..1. Keep in step with the effects in src/server/web/flat_reactions.js.
ArtShapes reaction_shapes(ReactionKind kind, double t, uint32_t seed, double width, double anchor_x, double anchor_y);

} // namespace ofe
