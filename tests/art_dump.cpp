// Prints the reactions and faces that the C++ code draws, for tests/web/art_parity.mjs.
//   {art}                                                  the art that the pages fetch
//   D <reaction> <duration ms>
//   R <reaction> <t> <seed> <width> <ax> <ay> | <shape> | ...
//   F <emotion> <t ms> <ms since switch> | <shape> | ...
// where <shape> is <top color> <bottom color> <group> <opacity> <x> <y> <x> <y> ...
#include "features/vision_types.hpp"
#include "overlay/flat_face.hpp"
#include "overlay/flat_reaction.hpp"

#include <cstdio>

using namespace ofe;

namespace {

void print_shapes(const ArtShapes& shapes) {
    for (const ArtShape& s : shapes) {
        std::printf(" | %u %u %d %.6f", s.argb, s.bottom, s.group, s.opacity);
        for (const ArtPoint& p : s.points) std::printf(" %.6f %.6f", p.x, p.y);
    }
    std::printf("\n");
}

} // namespace

int main() {
    const std::string_view art = flat_art_json();
    std::printf("%.*s\n", static_cast<int>(art.size()), art.data());

    struct Setup {
        uint32_t seed;
        double width, ax, ay;
    };
    constexpr Setup kSetups[] = {{7u, 1600.0 / 9.0, 0.3, 0.6}, {2000000000u, 100.0, 0.95, 0.05}};
    for (int r = static_cast<int>(ReactionKind::ThumbsUp); r <= static_cast<int>(ReactionKind::Lasers); ++r) {
        const auto kind = static_cast<ReactionKind>(r);
        const char* name = reaction_id_str(kind);
        std::printf("D %s %lld\n", name, static_cast<long long>(reaction_duration_ms(kind)));
        for (const Setup& s : kSetups) {
            for (double t = 0.05; t < 5.4; t += 0.89) {
                std::printf("R %s %.17g %u %.17g %.17g %.17g", name, t, s.seed, s.width, s.ax, s.ay);
                print_shapes(reaction_shapes(kind, t, s.seed, s.width, s.ax, s.ay));
            }
        }
    }
    for (int e = 0; e < kNumEmotions; ++e) {
        constexpr int64_t kSinceSwitch[] = {100, 850, 5000};
        for (int i = 0; i < 60; ++i) {
            const int64_t t = 1000 + 2477 * i;
            const int64_t since = kSinceSwitch[i % 3];
            std::printf("F %s %lld %lld", kEmotionNames[static_cast<size_t>(e)], static_cast<long long>(t),
                        static_cast<long long>(since));
            print_shapes(face_shapes(e, t, since));
        }
    }
    return 0;
}
