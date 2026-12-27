#include "overlay/overlay_renderer.hpp"
#include "overlay/flat_face.hpp"
#include "overlay/flat_reaction.hpp"
#include "overlay/watermark.hpp"
#include "test_macros.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <string>
#include <tuple>

using namespace ofe;

namespace {

constexpr ReactionKind kKinds[] = {
    ReactionKind::ThumbsUp, ReactionKind::ThumbsDown, ReactionKind::Fireworks, ReactionKind::Rain,
    ReactionKind::Balloons, ReactionKind::Confetti,   ReactionKind::Hearts,    ReactionKind::Lasers};

ReactionState fired(ReactionKind kind, uint64_t id) {
    ReactionState st;
    st.active = true;
    st.reaction = kind;
    st.trigger_id = id;
    return st;
}

std::vector<uint8_t> frame(int w, int h) {
    return std::vector<uint8_t>(static_cast<size_t>(w) * static_cast<size_t>(h) * 3, 90);
}

// Optional visual inspection: overlay_test <dir> writes PPM frames.
void dump(const std::string& dir, const std::string& name, const std::vector<uint8_t>& rgb, int w, int h) {
    if (dir.empty()) return;
    std::FILE* f = std::fopen((dir + "/" + name + ".ppm").c_str(), "wb");
    CHECK(f != nullptr);
    std::fprintf(f, "P6\n%d %d\n255\n", w, h);
    CHECK(std::fwrite(rgb.data(), 1, rgb.size(), f) == rgb.size());
    std::fclose(f);
}

bool same(const ArtShapes& a, const ArtShapes& b) {
    return std::equal(a.begin(), a.end(), b.begin(), b.end(), [](const ArtShape& x, const ArtShape& y) {
        return x.argb == y.argb && std::equal(x.points.begin(), x.points.end(), y.points.begin(), y.points.end(),
                                              [](const ArtPoint& p, const ArtPoint& q) { return p.x == q.x && p.y == q.y; });
    });
}

void test_fill() {
    // Exact coverage: a square covering half of the left pixel and all of the next.
    std::vector<uint8_t> rgb(4 * 2 * 3, 0);
    const ArtShape square{0xffffffff, {{0.5, 0}, {2, 0}, {2, 1}, {0.5, 1}}};
    fill_shapes(rgb.data(), 4, 2, {square}, 1.0, 0.0, 0.0);
    CHECK(rgb[0] == 128 && rgb[3] == 255 && rgb[6] == 0 && rgb[12] == 0);
    // Gradient from the top of the shape to its bottom.
    std::vector<uint8_t> gradient(4 * 2 * 3, 0);
    fill_shapes(gradient.data(), 4, 2, {{0xffff0000, {{0, 0}, {4, 0}, {4, 2}, {0, 2}}, 0xff0000ff}}, 1.0, 0.0, 0.0);
    CHECK(gradient[0] == 191 && gradient[2] == 64 && gradient[12] == 64 && gradient[14] == 191);
    // A fading group of overlapping parts looks like one piece.
    std::vector<uint8_t> group(4 * 2 * 3, 0);
    fill_shapes(group.data(), 4, 2,
                {{0xffffffff, {{0, 0}, {3, 0}, {3, 2}, {0, 2}}, 0xffffffff, 1, 0.5}, {0xffffffff, {{1, 0}, {4, 0}, {4, 2}, {1, 2}}, 0xffffffff, 1, 0.5}},
                1.0, 0.0, 0.0);
    CHECK(std::all_of(group.begin(), group.end(), [](uint8_t v) { return v == 128; }));
    // Mostly outside of the picture, in every direction.
    std::vector<uint8_t> clipped(4 * 2 * 3, 0);
    fill_shapes(clipped.data(), 4, 2, {{0xff0000ff, {{-900, -900}, {900, -900}, {900, 900}, {-900, 900}}}}, 1.0, 0.0, 0.0);
    CHECK(clipped[0] == 0 && clipped[2] == 255 && clipped[23] == 255);
    // Long rows are blended several pixels at a time and must look the same as short ones.
    const auto bar = [](int w) {
        std::vector<uint8_t> out = frame(w, 1);
        fill_shapes(out.data(), w, 1, {{0x63c81e78, {{0, 0}, {w - 0.5, 0}, {w - 0.5, 1}, {0, 1}}}}, 1.0, 0.0, 0.0);
        return out;
    };
    const std::vector<uint8_t> narrow = bar(2), wide = bar(103);
    for (size_t x = 0; x < 102; ++x) CHECK(std::equal(&narrow[0], &narrow[3], &wide[x * 3]));
    CHECK(narrow[0] != 90 && std::equal(&narrow[3], &narrow[3] + 3, &wide[size_t{102} * 3]));
    // The search for the next edge in a row skips ahead in blocks and must not miss one at any distance.
    for (int from = 0; from < 40; ++from) {
        for (int to = from + 1; to <= 40; ++to) {
            std::vector<uint8_t> row(40 * 3, 0);
            const double x0 = from, x1 = to;
            fill_shapes(row.data(), 40, 1, {{0xffffffff, {{x0, 0}, {x1, 0}, {x1, 0.5}, {40, 0.5}, {40, 1}, {0, 1}, {0, 0.5}, {x0, 0.5}}}}, 1.0, 0.0, 0.0);
            for (int x = 0; x < 40; ++x) CHECK(row[static_cast<size_t>(x) * 3] == (x >= from && x < to ? 255 : 128));
        }
    }
}

void test_faces() {
    for (int e = 0; e < kNumEmotions; ++e) {
        const std::string_view svg = emotion_svg(kEmotionNames[static_cast<size_t>(e)]);
        CHECK(svg.find("class=\"blink\"") != std::string_view::npos);
        std::set<size_t> part_counts;
        for (int64_t t = 0; t < 60000; t += 50) {
            const ArtShapes shapes = face_shapes(e, t, 10000);
            CHECK(same(shapes, face_shapes(e, t, 10000))); // stateless: same time, same picture
            CHECK(!same(shapes, face_shapes(e, t + 50, 10000)));
            for (const ArtShape& s : shapes) {
                for (const ArtPoint& p : s.points) {
                    CHECK(p.x > -kFaceMargin && p.x < 100 + kFaceMargin && p.y > -kFaceMargin && p.y < 100 + kFaceMargin);
                }
            }
            part_counts.insert(shapes.size());
        }
        CHECK(part_counts.size() > 2); // several expressions
    }
    (void)face_shapes(-1, -5, -5);
    (void)face_shapes(99, INT64_MAX, 0);
}

void test_reactions(const std::string& dir) {
    OverlayRenderer r({true, false});
    uint64_t id = 0;
    int64_t now = 1000;
    for (const ReactionKind kind : kKinds) {
        const std::string name = reaction_id_str(kind);
        CHECK(!r.visible(now));
        const ReactionState st = fired(kind, ++id);
        r.update({}, st, {}, now);
        CHECK(r.visible(now));

        const int64_t dur = reaction_duration_ms(kind);
        double total_ms = 0.0;
        int frames = 0;
        for (int64_t t = 0; t < dur; t += 200, ++frames) {
            auto rgb = frame(1280, 720);
            const auto t0 = std::chrono::steady_clock::now();
            r.draw(rgb.data(), 1280, 720, now + t);
            total_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (t == 1200) {
                CHECK(rgb != frame(1280, 720));
                auto again = frame(1280, 720);
                r.draw(again.data(), 1280, 720, now + t);
                CHECK(again == rgb); // stateless: same time, same picture
            }
            if (t == 600 || t == 1000 || t == 1600 || t == 2400) {
                dump(dir, name + "_" + std::to_string(t), rgb, 1280, 720);
            }
        }
        std::cout << name << ": " << total_ms / frames << " ms/frame\n";

        // The same trigger must not restart, and the frame is untouched once it ends.
        now += dur;
        r.update({}, st, {}, now);
        CHECK(!r.visible(now));
        auto rgb = frame(64, 64);
        r.draw(rgb.data(), 64, 64, now);
        CHECK(rgb == frame(64, 64));
    }
}

void test_emotion(const std::string& dir) {
    OverlayRenderer r({false, true});
    FramingState framing;
    framing.face_rel.valid = true;
    framing.face_rel.x = 0.4f;
    framing.face_rel.y = 0.55f;
    framing.face_rel.w = 0.2f;
    framing.face_rel.h = 0.35f;
    EmotionState st;
    r.update(st, fired(ReactionKind::Hearts, 1), framing, 0);
    CHECK(!r.visible(0)); // reactions disabled in this config

    for (int i = 0; i < kNumEmotions; ++i) {
        st.visible = true;
        st.emotion_index = i;
        r.update(st, {}, framing, 1000 * (i + 1));
        auto rgb = frame(640, 360);
        r.draw(rgb.data(), 640, 360, 1000 * (i + 1) + 600);
        // Drawn beside the face (x = 0.51, y = 0.40) and nowhere near the far corner.
        const size_t center = (size_t{147} * 640 + 326) * 3;
        CHECK(!std::equal(rgb.begin() + static_cast<long>(center), rgb.begin() + static_cast<long>(center) + 3,
                          frame(1, 1).begin()));
        CHECK(rgb[(size_t{350} * 640 + 20) * 3] == 90);
        // Small enough not to cover the face: an eighth of the height, plus tears and other extras around it.
        for (size_t p = 0; p < rgb.size(); ++p) {
            const long x = static_cast<long>(p / 3 % 640), y = static_cast<long>(p / 3 / 640);
            if (std::abs(x - 326) > 45 || std::abs(y - 144) > 45) CHECK(rgb[p] == 90);
        }
        constexpr int kFrames = 20;
        auto large = frame(1280, 720);
        const auto t0 = std::chrono::steady_clock::now();
        for (int f = 0; f < kFrames; ++f) r.draw(large.data(), 1280, 720, 1000 * (i + 1) + f * 33);
        std::cout << "emotion " << kEmotionNames[static_cast<size_t>(i)] << ": "
                  << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / kFrames << " ms/frame\n";
        dump(dir, std::string("emotion_") + kEmotionNames[static_cast<size_t>(i)], rgb, 640, 360);
    }
    st.visible = false;
    r.update(st, {}, framing, 20000);
    CHECK(r.visible(20050)); // fading
    CHECK(!r.visible(20500));
}

void test_any_frame_size() {
    OverlayRenderer r({true, true});
    EmotionState emo;
    emo.visible = true;
    uint64_t id = 0;
    for (const auto& [w, h] : {std::pair{2, 2}, {64, 64}, {33, 640}, {640, 34}}) {
        for (const ReactionKind kind : kKinds) {
            r.update(emo, fired(kind, ++id), {}, 0);
            for (int64_t t = 0; t < 5200; t += 130) {
                auto rgb = frame(w, h);
                r.draw(rgb.data(), w, h, t);
            }
        }
    }
    r.draw(nullptr, 64, 64, 0);
}

void test_os_release() {
    CHECK(parse_os_release("NAME=\"CachyOS Linux\"\nPRETTY_NAME=\"CachyOS\"\nID=cachyos\n") == "CachyOS");
    CHECK(parse_os_release("NAME=Fedora\nVERSION=1") == "Fedora");
    CHECK(parse_os_release("PRETTY_NAME=\nNAME='Arch Linux'\r\n") == "Arch Linux");
    CHECK(parse_os_release("PRETTY_NAME=\"A \\\"b\\\" \\$c\"\n") == "A \"b\" $c");
    CHECK(parse_os_release("# PRETTY_NAME=no\n  PRETTY_NAME=\"  Debian GNU/Linux 12  \"  \n") == "Debian GNU/Linux 12");
    CHECK(parse_os_release("PRETTY_NAME=\"a\tb\x1b[0m\x7f\"") == "ab[0m");
    CHECK(parse_os_release("PRETTY_NAME=\"\u041a\u0430x\"") == "??x");
    CHECK(parse_os_release("PRETTY_NAME=" + std::string(100000, 'x')).size() == 256);
    for (const char* none : {"", "\n\n", "=", "PRETTY_NAME", "PRETTY_NAME=\"\nNAME=\"", "MY_NAME=x", "ID=arch"}) {
        CHECK(parse_os_release(none).empty());
    }
    CHECK(parse_os_release(std::string("PRETTY_NAME=a\0b", 15)) == "ab");
    CHECK(!distribution_name().empty());
}

void test_watermark(const std::string& dir) {
    const Watermark mark = make_watermark("CachyOS");
    // One pixel per unit on black. The logo is dark on a light tile, which its holes show: the belly and the feet.
    const int w = static_cast<int>(std::ceil(mark.width)), h = 100;
    std::vector<uint8_t> rgb(static_cast<size_t>(w * h) * 3, 0);
    fill_shapes(rgb.data(), w, h, mark.shapes, 1.0, 0.0, 0.0);
    const auto logo = [&](double x, double y) { // in the units of the SVG file
        const auto at = [](double v) { return static_cast<size_t>(14.0 + v * 72.0 / 495.0); };
        return static_cast<int>(rgb[(at(y) * static_cast<size_t>(w) + at(x)) * 3]);
    };
    CHECK(logo(20, 250) < 80 && logo(475, 250) < 80);    // both halves of the frame
    CHECK(logo(80, 80) > 200);                           // inside the frame, beside the penguin
    CHECK(logo(240, 110) < 80);                          // head
    CHECK(logo(240, 280) > 200);                         // belly
    CHECK(logo(155, 370) > 200 && logo(340, 370) > 200); // feet
    // Letters are open in the middle, too: how often an outline runs around the center of its box.
    const auto turns_around_center = [](char c) {
        const std::vector<ArtPoint> points = make_watermark(std::string(1, c)).shapes.back().points;
        const auto [left, right] = std::minmax_element(points.begin(), points.end(), [](auto& a, auto& b) { return a.x < b.x; });
        const auto [top, bottom] = std::minmax_element(points.begin(), points.end(), [](auto& a, auto& b) { return a.y < b.y; });
        const double x = (left->x + right->x) / 2, y = (top->y + bottom->y) / 2 + 0.01;
        int turns = 0;
        for (size_t i = 0; i < points.size(); ++i) {
            const ArtPoint &a = points[i], &b = points[(i + 1) % points.size()];
            if ((a.y <= y) != (b.y <= y) && a.x + (b.x - a.x) * (y - a.y) / (b.y - a.y) > x) turns += a.y < b.y ? 1 : -1;
        }
        return std::abs(turns);
    };
    for (const char open : {'O', 'o', 'D', '0', 'Q'}) CHECK(turns_around_center(open) == 0);
    for (const char filled : {'.', '-', 'H', 'I', 'l'}) CHECK(turns_around_center(filled) == 1);

    // Every character has a picture, and what has none is shown as "?".
    for (char c = '!'; c <= '~'; ++c) {
        const Watermark one = make_watermark(std::string(1, c));
        CHECK(one.shapes.size() == mark.shapes.size() - 7 + 1);
        for (const ArtPoint& p : one.shapes.back().points) CHECK(p.x > 90 && p.x < 130 && p.y > 50 && p.y < 90);
    }
    CHECK(same(make_watermark("\u00e9\n\x01").shapes, make_watermark("?").shapes));
    CHECK(same(make_watermark("\x80\xff").shapes, make_watermark("?").shapes)); // broken UTF-8
    CHECK(make_watermark("").shapes.size() == mark.shapes.size() - 7);
    // Long names are cut.
    const Watermark longest = make_watermark(std::string(5000, 'W'));
    CHECK(same(longest.shapes, make_watermark(std::string(29, 'W') + "...").shapes));

    const std::string svg = watermark_svg(mark);
    CHECK(svg.starts_with("<svg ") && svg.ends_with("</g></svg>") && svg.find("CachyOS") == std::string::npos);
    CHECK(watermark_svg({}).empty());
    // Text from the system never reaches the markup.
    CHECK(watermark_svg(make_watermark("<script>&\"'")).find("script") == std::string::npos);

    // Only the watermark: always visible, never animating, in the bottom right corner.
    OverlayConfig cfg;
    CHECK(!cfg.any());
    CHECK(!OverlayRenderer(cfg).visible(0));
    cfg.watermark = mark;
    CHECK(cfg.any());
    OverlayRenderer r(cfg);
    CHECK(r.visible(0) && !r.animating(0));
    for (const auto& [name, fw, fh] : {std::tuple{"720", 1280, 720}, {"portrait", 720, 1280}, {"square", 720, 720}, {"1080", 1920, 1080}}) {
        for (const int shade : {8, 128, 248}) {
            const std::vector<uint8_t> before(static_cast<size_t>(fw * fh) * 3, static_cast<uint8_t>(shade));
            std::vector<uint8_t> out = before;
            r.draw(out.data(), fw, fh, 0);
            dump(dir, "watermark_" + std::string(name) + "_" + std::to_string(shade), out, fw, fh);
            int x0 = fw, y0 = fh, x1 = 0, y1 = 0;
            for (int y = 0; y < fh; ++y) {
                for (int x = 0; x < fw; ++x) {
                    if (out[static_cast<size_t>(y * fw + x) * 3] == shade) continue;
                    x0 = std::min(x0, x), y0 = std::min(y0, y), x1 = std::max(x1, x), y1 = std::max(y1, y);
                }
            }
            const int margin = 3 * std::min(fw, fh) / 100;
            CHECK(x0 > fw / 2 && y1 - y0 <= fh * 9 / 100 + 1 && y1 - y0 > fh / 25);
            CHECK(std::abs(fw - 1 - x1 - margin) <= 2 && std::abs(fh - 1 - y1 - margin) <= 2);
        }
    }
    constexpr int kFrames = 200;
    auto large = frame(1920, 1080);
    const auto t0 = std::chrono::steady_clock::now();
    for (int f = 0; f < kFrames; ++f) r.draw(large.data(), 1920, 1080, 0);
    std::cout << "watermark at 1080p: "
              << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / kFrames << " ms/frame\n";
    // Tiny frames must not crash.
    for (const auto& [fw, fh] : {std::pair{2, 2}, {64, 2}, {2, 64}}) {
        auto tiny = frame(fw, fh);
        r.draw(tiny.data(), fw, fh, 0);
    }
    // A reaction on top animates as usual.
    cfg.reactions = true;
    OverlayRenderer both(cfg);
    both.update({}, fired(ReactionKind::Hearts, 1), {}, 0);
    CHECK(both.animating(100) && !both.animating(60000) && both.visible(60000));
}

} // namespace

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : "";
    test_fill();
    test_faces();
    test_reactions(dir);
    test_emotion(dir);
    test_any_frame_size();
    test_os_release();
    test_watermark(dir);
    std::cout << "All overlay tests passed!\n";
    return 0;
}
