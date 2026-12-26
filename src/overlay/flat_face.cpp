#include "overlay/flat_face.hpp"

#include "features/vision_types.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <functional>
#include <optional>
#include <utility>

namespace ofe {

namespace {

constexpr double kPi = 3.141592653589793;

using Outline = std::vector<ArtPoint>;

// ---------------------------------------------------------------------------------------------------
// Outline helpers. Every face part has exactly kPoints points, starting at its left end, running over
// the top to the right and back along the bottom. That is what lets any part morph into any other.
// ---------------------------------------------------------------------------------------------------
constexpr int kPoints = 64;
constexpr int kHalf = kPoints / 2;

Outline ellipse(double cx, double cy, double rx, double ry) {
    Outline o;
    for (int i = 0; i < kPoints; ++i) {
        const double a = 2.0 * kPi * (i + 0.5) / kPoints;
        o.push_back({cx - rx * std::cos(a), cy - ry * std::sin(a)});
    }
    return o;
}

// Line of width `w` with round ends along a center line, u = 0..1.
Outline stroke(const std::function<ArtPoint(double)>& center, double w) {
    double length = 0.0;
    for (int i = 0; i < 40; ++i) {
        const ArtPoint a = center(i / 40.0), b = center((i + 1) / 40.0);
        length += std::hypot(b.x - a.x, b.y - a.y);
    }
    const double cap = std::min(0.5, 0.5 * w / std::max(length, w));
    Outline o(kPoints);
    for (int i = 0; i < kHalf; ++i) {
        // Four samples for each round end, the rest spread along the line.
        double u, r;
        const int k = std::min(i, kHalf - 1 - i);
        if (k < 4) {
            const double a = kPi / 2.0 * (k + 0.5) / 4.0;
            u = cap * (1.0 - std::cos(a));
            r = std::sin(a);
            if (k != i) u = 1.0 - u;
        } else {
            u = cap + (1.0 - 2.0 * cap) * (i - 3.5) / (kHalf - 8.0);
            r = 1.0;
        }
        const ArtPoint c = center(u), a = center(std::max(0.0, u - 0.01)), b = center(std::min(1.0, u + 0.01));
        const double len = std::max(1e-9, std::hypot(b.x - a.x, b.y - a.y));
        const double nx = (b.y - a.y) / len * r * w / 2.0, ny = -(b.x - a.x) / len * r * w / 2.0;
        o[static_cast<size_t>(i)] = {c.x + nx, c.y + ny};
        o[static_cast<size_t>(kPoints - 1 - i)] = {c.x - nx, c.y - ny};
    }
    return o;
}

Outline curve(ArtPoint a, ArtPoint b, ArtPoint c, double w) { // quadratic
    return stroke([=](double u) {
        const double v = 1.0 - u;
        return ArtPoint{v * v * a.x + 2.0 * u * v * b.x + u * u * c.x, v * v * a.y + 2.0 * u * v * b.y + u * u * c.y};
    }, w);
}
Outline line(ArtPoint a, ArtPoint b, double w) { return curve(a, {(a.x + b.x) / 2.0, (a.y + b.y) / 2.0}, b, w); }

Outline wave(double x0, double x1, double y, double amp, double waves, double w) {
    return stroke([=](double u) { return ArtPoint{x0 + (x1 - x0) * u, y - amp * std::sin(2.0 * kPi * waves * u)}; }, w);
}

// Open mouth between (x0, y) and (x1, y). `top` and `bottom` push the lips down, negative is up.
Outline mouth(double x0, double x1, double y, double top, double bottom) {
    Outline o(kPoints);
    for (int i = 0; i < kHalf; ++i) {
        const double s = -std::cos(kPi * (i + 0.5) / kHalf); // -1..1, dense at the corners
        const double x = (x0 + x1) / 2.0 + s * (x1 - x0) / 2.0;
        const double bulge = std::pow(1.0 - s * s, 0.6);
        o[static_cast<size_t>(i)] = {x, y + top * bulge};
        o[static_cast<size_t>(kPoints - 1 - i)] = {x, y + bottom * bulge};
    }
    return o;
}

Outline round_rect(double cx, double cy, double w, double h, double r) {
    Outline o;
    const auto corner = [&](double x, double y, double from) {
        for (int i = 0; i < kPoints / 4; ++i) {
            const double a = from + kPi / 2.0 * i / (kPoints / 4 - 1);
            o.push_back({x - r * std::cos(a), y - r * std::sin(a)});
        }
    };
    corner(cx - w / 2 + r, cy - h / 2 + r, 0.0);
    corner(cx + w / 2 - r, cy - h / 2 + r, kPi / 2.0);
    corner(cx + w / 2 - r, cy + h / 2 - r, kPi);
    corner(cx - w / 2 + r, cy + h / 2 - r, kPi * 1.5);
    return o;
}

Outline heart(double cx, double cy, double size) {
    Outline o;
    for (int i = 0; i < kPoints; ++i) {
        const double a = -kPi / 2.0 + 2.0 * kPi * (i + 0.5) / kPoints;
        const double y = 13.0 * std::cos(a) - 5.0 * std::cos(2 * a) - 2.0 * std::cos(3 * a) - std::cos(4 * a);
        o.push_back({cx + size * 0.5 * std::pow(std::sin(a), 3.0), cy - size * (y + 2.5) / 32.0});
    }
    return o;
}

Outline drop(double cx, double cy, double size) {
    Outline o;
    for (int i = 0; i < kPoints; ++i) {
        const double a = 2.0 * kPi * (i + 0.5) / kPoints;
        const double up = std::max(0.0, std::sin(a));
        o.push_back({cx - size * 0.32 * std::cos(a) * (1.0 - 0.75 * up * up), cy + size * (0.18 - (0.32 + 0.36 * up * up) * std::sin(a))});
    }
    return o;
}

// Spreads points along a polygon, keeping its corners. `v` starts at the left and runs clockwise.
Outline polygon(const Outline& v) {
    double total = 0.0;
    std::vector<double> at{0.0};
    for (size_t i = 0; i < v.size(); ++i) {
        const ArtPoint b = v[(i + 1) % v.size()];
        total += std::hypot(b.x - v[i].x, b.y - v[i].y);
        at.push_back(total);
    }
    Outline o;
    for (int i = 0; i < kPoints; ++i) {
        const double d = total * i / kPoints;
        size_t k = 0;
        while (k + 1 < v.size() && at[k + 1] <= d) ++k;
        const ArtPoint a = v[k], b = v[(k + 1) % v.size()];
        const double u = (d - at[k]) / (at[k + 1] - at[k]);
        o.push_back({a.x + (b.x - a.x) * u, a.y + (b.y - a.y) * u});
    }
    for (size_t k = 0; k < v.size(); ++k) o[static_cast<size_t>(std::lround(at[k] / total * kPoints)) % kPoints] = v[k];
    return o;
}

Outline cross(double cx, double cy, double r, double w) {
    const double h = w / 2.0;
    Outline v;
    for (const auto& [x, y] : Outline{{-r, -h}, {-h, -h}, {-h, -r}, {h, -r}, {h, -h}, {r, -h}, {r, h}, {h, h}, {h, r}, {-h, r}, {-h, h}, {-r, h}}) {
        v.push_back({cx + (x - y) * std::sqrt(0.5), cy + (x + y) * std::sqrt(0.5)});
    }
    return polygon(v);
}

// Tight shut eye, ">" for the left one.
Outline squint(double cx, double cy, double r) {
    return stroke([=](double u) {
        const double k = std::abs(2.0 * u - 1.0);
        return ArtPoint{cx + r * (0.8 - 1.6 * std::pow(k, 1.2)), cy + r * 0.75 * (2.0 * u - 1.0)};
    }, 4.2);
}

Outline mirrored(const Outline& o) {
    Outline m(o.size());
    for (size_t i = 0; i < o.size(); ++i) m[(kHalf - 1 + kPoints - i) % kPoints] = {100.0 - o[i].x, o[i].y};
    return m;
}

// ---------------------------------------------------------------------------------------------------
// Faces
// ---------------------------------------------------------------------------------------------------
enum Slot { kBackL, kBackR, kWhiteL, kWhiteR, kEyeL, kEyeR, kBrowL, kBrowR, kMouth, kIn1, kIn2, kIn3, kIn4, kIn5, kOver1, kOver2, kSlots };

constexpr uint32_t kInk = 0x333333;
constexpr uint32_t kWhite = 0xffffff;
constexpr uint32_t kTongue = 0xf2607d;
constexpr uint32_t kBlush = 0xf58fb4;

struct Part {
    size_t outline; // index into the pool
    uint32_t rgb;
};

struct Pose {
    double bounce = 0.0; // height of the jumps
    double shake = 0.0;
    double tilt = 0.0; // degrees
    double talk = 0.0; // how much the mouth opens and closes
    bool eyes_move = true; // blinks and looks around
    std::array<std::optional<Part>, kSlots> parts{};
};

// Something small that repeatedly leaves the face, such as a tear.
struct Emitter {
    Sprite sprite;
    uint32_t rgb;
    double x, y, dx, dy;
    int period_ms, phase_ms;
    double size;
    int pose; // only while this pose shows, -1 = always
};

struct Face {
    uint32_t rgb;
    double glance; // how far the eyes wander
    std::vector<Pose> poses; // the first one is the resting face
    std::vector<Emitter> emitters;
};

struct Art {
    std::vector<Outline> pool;
    std::array<Face, kNumEmotions> faces; // same order as kEmotionNames
};

class Builder {
public:
    explicit Builder(Art& art) : art_(art) {}

    size_t add(Outline o) {
        // Tenths are exact enough, and make the browser use the very same numbers.
        for (ArtPoint& p : o) p = {std::round(p.x * 10.0) / 10.0, std::round(p.y * 10.0) / 10.0};
        for (size_t i = 0; i < art_.pool.size(); ++i) {
            if (std::equal(o.begin(), o.end(), art_.pool[i].begin(), art_.pool[i].end(),
                           [](const ArtPoint& a, const ArtPoint& b) { return a.x == b.x && a.y == b.y; })) return i;
        }
        art_.pool.push_back(std::move(o));
        return art_.pool.size() - 1;
    }
    void one(Pose& p, int slot, const Outline& o, uint32_t rgb = kInk) { p.parts[static_cast<size_t>(slot)] = Part{add(o), rgb}; }
    // `slot` is the left one of a pair, the right one is mirrored.
    void both(Pose& p, int slot, const Outline& o, uint32_t rgb = kInk) {
        one(p, slot, o, rgb);
        one(p, slot + 1, mirrored(o), rgb);
    }

    void dots(Pose& p, double rx = 4.6, double ry = 6.6, double x = 30, double y = 40) { both(p, kEyeL, ellipse(x, y, rx, ry)); }
    void happy_eyes(Pose& p) { both(p, kEyeL, curve({21, 42}, {30, 28}, {39, 42}, 4.2)); }
    void shut_eyes(Pose& p, double y = 41) { both(p, kEyeL, curve({21, y - 1}, {30, y + 7}, {39, y - 1}, 4.4)); }
    void squint_eyes(Pose& p) { both(p, kEyeL, squint(30, 41, 9)); }
    void round_eyes(Pose& p, double white, double pupil, double y = 38) {
        both(p, kWhiteL, ellipse(30, y, white, white), kWhite);
        both(p, kEyeL, ellipse(30, y, pupil, pupil));
    }
    void worried_brows(Pose& p, double y = 27) { both(p, kBrowL, curve({17, y + 3}, {30, y + 2}, {37, y - 7}, 4.0)); }
    void angry_brows(Pose& p, double y = 27) { both(p, kBrowL, curve({17, y - 4}, {29, y - 2}, {41, y + 7}, 4.8)); }
    void blush(Pose& p, uint32_t rgb = kBlush) { both(p, kBackL, ellipse(17, 58, 7, 6), rgb); }
    void teeth(Pose& p, double y, double w, double h) {
        one(p, kMouth, round_rect(50, y, w, h, h / 2));
        one(p, kIn1, round_rect(50, y, w - 5, h - 5, (h - 5) / 2), kWhite);
        one(p, kIn2, line({50 - w / 2 + 2, y}, {50 + w / 2 - 2, y}, 2));
        const std::array<double, 3> xs{-0.22, 0.0, 0.22};
        for (int i = 0; i < 3; ++i) {
            const double x = 50 + xs[static_cast<size_t>(i)] * w;
            one(p, kIn3 + i, line({x, y - h / 2 + 1.5}, {x + 0.01, y + h / 2 - 1.5}, 2));
        }
    }
    void shades(Pose& p) {
        both(p, kEyeL, round_rect(31, 40, 29, 19, 7));
        both(p, kBrowL, curve({0.5, 31}, {9, 35}, {20, 37}, 3.4));
        one(p, kOver1, line({42, 38}, {58, 38}, 3.4));
        one(p, kOver2, line({24, 36}, {31, 34}, 3), 0x8a8a8a);
    }

private:
    Art& art_;
};

Art build_art() {
    Art art;
    Builder b(art);
    // Pool entries 0.. are the shared sprites, in enum order.
    b.add(round_rect(0, 0, 100, 100, 27));
    b.add(ellipse(0, 0, 50, 50));
    b.add(heart(0, 0, 100));
    b.add(drop(0, 0, 100));
    b.add({{-32, -40}, {32, -40}, {32, -26}, {-8, 26}, {32, 26}, {32, 40}, {-32, 40}, {-32, 26}, {8, -26}, {-32, -26}});

    { // Anger
        Face& f = art.faces[0];
        f.rgb = 0xf46d2f;
        f.glance = 2.0;
        Pose rest;
        rest.shake = 0.4;
        b.dots(rest, 4.4, 6.0, 33, 43);
        b.angry_brows(rest);
        b.one(rest, kMouth, mouth(33, 67, 74, -15, -4));

        Pose grit = rest;
        grit.shake = 1.6;
        b.teeth(grit, 68, 50, 19);

        Pose yell = rest;
        yell.shake = 1.2;
        yell.bounce = 5;
        yell.talk = 0.22;
        b.angry_brows(yell, 23);
        b.one(yell, kMouth, mouth(28, 72, 60, -8, 30));
        b.one(yell, kIn1, mouth(38, 62, 80, -8, 6), kTongue);

        Pose glare = rest;
        glare.eyes_move = false;
        glare.tilt = -5;
        b.both(glare, kEyeL, line({26, 42}, {41, 44}, 5.5));
        b.one(glare, kMouth, wave(32, 68, 71, 3, 2.0, 4.6));

        Pose taped = rest;
        taped.shake = 1.0;
        b.one(taped, kMouth, cross(50, 70, 17, 10));

        Pose boil = rest; // puffed up, about to burst
        boil.shake = 2.2;
        boil.eyes_move = false;
        b.squint_eyes(boil);
        b.angry_brows(boil, 22);
        b.both(boil, kBackL, ellipse(20, 64, 14, 12), 0xdb3d1c);
        b.one(boil, kMouth, wave(41, 59, 70, 2, 1.5, 4.6));
        f.poses = {rest, grit, yell, glare, taped, boil};
        f.emitters = {{Sprite::Dot, kWhite, 4, 22, -14, -26, 1300, 0, 13, 5}, {Sprite::Dot, kWhite, 96, 22, 14, -26, 1300, 500, 13, 5},
                      {Sprite::Dot, kWhite, 4, 22, -14, -26, 1100, 600, 10, 2}, {Sprite::Dot, kWhite, 96, 22, 14, -26, 1100, 100, 10, 2}};
    }
    { // Contempt
        Face& f = art.faces[1];
        f.rgb = 0x9696a0;
        f.glance = 2.5;
        Pose rest;
        b.one(rest, kEyeL, mouth(28, 40, 39.5, 0, 9));
        b.one(rest, kEyeR, mouth(68, 80, 39.5, 0, 9));
        b.both(rest, kBrowL, line({19, 38}, {42, 38}, 4.4));
        b.one(rest, kMouth, curve({34, 68}, {56, 74}, {68, 60}, 5));

        Pose shades = rest;
        shades.eyes_move = false;
        shades.tilt = 4;
        b.shades(shades);
        b.one(shades, kMouth, curve({36, 70}, {60, 76}, {72, 60}, 6.5));

        Pose roll = rest;
        roll.tilt = -4;
        roll.eyes_move = false;
        b.round_eyes(roll, 11, 4.6);
        b.one(roll, kEyeL, ellipse(33, 31, 4.6, 4.6));
        b.one(roll, kEyeR, ellipse(73, 31, 4.6, 4.6));
        b.both(roll, kBrowL, curve({19, 26}, {30, 17}, {41, 24}, 4));
        b.one(roll, kMouth, line({36, 70}, {64, 70}, 5));

        Pose brow = rest;
        brow.tilt = 6;
        b.one(brow, kBrowR, curve({60, 26}, {71, 15}, {82, 27}, 4.6));
        b.one(brow, kEyeR, ellipse(74, 40, 4.6, 6));
        b.one(brow, kMouth, curve({36, 71}, {50, 71}, {64, 64}, 5));

        Pose blank = rest; // "= ="
        blank.eyes_move = false;
        b.both(blank, kEyeL, line({19, 45}, {42, 45}, 3.6));
        b.both(blank, kBrowL, line({19, 37}, {42, 37}, 3.6));
        b.one(blank, kMouth, line({42, 68}, {58, 68}, 4.6));
        b.one(blank, kOver1, drop(86, 24, 26), kWhite);

        Pose sigh = rest;
        sigh.bounce = 0;
        sigh.eyes_move = false;
        b.shut_eyes(sigh);
        b.one(sigh, kMouth, mouth(43, 57, 70, -5, 5));
        f.poses = {rest, shades, roll, brow, blank, sigh};
        f.emitters = {{Sprite::Dot, kWhite, 58, 74, 34, 6, 1200, 0, 12, 5}};
    }
    { // Disgust
        Face& f = art.faces[2];
        f.rgb = 0x86b34c;
        f.glance = 2.0;
        const uint32_t cheek = 0x6b9638;
        Pose rest;
        b.dots(rest, 4.4, 4.2, 32, 43);
        b.both(rest, kBrowL, curve({19, 34}, {31, 32}, {42, 38}, 4.6));
        b.blush(rest, cheek);
        b.one(rest, kMouth, wave(28, 72, 70, 3.6, 2.0, 4.8));

        Pose dizzy = rest;
        dizzy.tilt = 7;
        dizzy.eyes_move = false;
        b.both(dizzy, kEyeL, cross(30, 40, 10, 5));
        dizzy.parts[kBrowL].reset();
        dizzy.parts[kBrowR].reset();
        b.one(dizzy, kMouth, wave(24, 76, 70, 4, 2.5, 4.8));

        Pose bleh = rest;
        bleh.shake = 0.8;
        bleh.eyes_move = false;
        b.squint_eyes(bleh);
        b.worried_brows(bleh, 25);
        b.one(bleh, kMouth, mouth(31, 69, 60, 0, 17));
        b.one(bleh, kIn1, round_rect(50, 76, 19, 26, 9.4), kTongue);
        b.one(bleh, kIn2, line({50, 66}, {50.01, 79}, 2), 0xc93f5e);

        Pose gulp = rest;
        gulp.shake = 0.7;
        b.both(gulp, kBackL, ellipse(21, 66, 15, 13), cheek);
        b.round_eyes(gulp, 10, 3.6);
        b.worried_brows(gulp, 20);
        b.one(gulp, kMouth, wave(40, 60, 70, 2, 1.5, 4.6));

        Pose sick = rest;
        sick.shake = 0.9;
        sick.eyes_move = false;
        b.squint_eyes(sick);
        b.one(sick, kMouth, ellipse(50, 67, 17, 13));
        b.one(sick, kIn1, round_rect(50, 87, 23, 40, 9), 0xc6e04a);
        b.one(sick, kIn2, ellipse(46, 84, 2.6, 5), 0x9fbf2c);
        f.poses = {rest, dizzy, bleh, gulp, sick};
        f.emitters = {{Sprite::Dot, cheek, 22, 6, -4, -22, 1900, 0, 8, -1}, {Sprite::Dot, cheek, 74, 6, 5, -22, 2300, 900, 10, -1},
                      {Sprite::Drop, 0xc6e04a, 50, 100, 0, 16, 700, 0, 12, 4}};
    }
    { // Fear
        Face& f = art.faces[3];
        f.rgb = 0xefc9bf;
        f.glance = 3.5;
        const uint32_t red = 0xe8475c;
        Pose rest;
        rest.shake = 0.8;
        b.both(rest, kWhiteL, ellipse(31, 43, 8.6, 11), kWhite);
        b.both(rest, kEyeL, ellipse(31, 43, 4.2, 6));
        b.worried_brows(rest, 25);
        b.blush(rest, 0xf0a0a0);
        b.one(rest, kMouth, mouth(37, 63, 77, -14, -2));

        Pose chatter = rest;
        chatter.shake = 1.8;
        b.teeth(chatter, 71, 46, 17);

        Pose scream = rest;
        scream.bounce = 4;
        scream.talk = 0.12;
        b.round_eyes(scream, 12, 3.4, 36);
        b.worried_brows(scream, 17);
        b.one(scream, kMouth, ellipse(50, 73, 11, 18));
        b.one(scream, kIn1, ellipse(50, 83, 6.4, 5), kTongue);

        Pose hide = rest;
        hide.shake = 1.4;
        hide.eyes_move = false;
        hide.parts[kWhiteL].reset();
        hide.parts[kWhiteR].reset();
        b.squint_eyes(hide);
        b.one(hide, kMouth, wave(33, 67, 71, 3, 2.0, 4.6));

        Pose tiny = rest;
        b.round_eyes(tiny, 13, 2.6, 41);
        b.blush(tiny, red);
        b.one(tiny, kMouth, ellipse(50, 72, 4, 4));
        f.poses = {rest, chatter, scream, hide, tiny};
        f.emitters = {{Sprite::Drop, kWhite, 14, 8, 0, 34, 1500, 0, 17, -1}, {Sprite::Drop, kWhite, 86, 6, 0, 36, 1700, 700, 19, -1},
                      {Sprite::Drop, kWhite, 50, 4, 0, 14, 1900, 300, 14, -1}};
    }
    { // Happiness
        Face& f = art.faces[4];
        f.rgb = 0xffc31a;
        f.glance = 3.0;
        Pose rest;
        rest.bounce = 2.5;
        rest.talk = 0.05;
        b.happy_eyes(rest);
        b.one(rest, kMouth, mouth(26, 74, 57, 0, 27));
        b.one(rest, kIn1, mouth(37, 63, 77, -8, 5.5), kTongue);

        Pose smile;
        smile.tilt = 4;
        smile.bounce = 1.5;
        b.dots(smile);
        b.blush(smile, 0xff9c5a);
        b.one(smile, kMouth, curve({24, 59}, {50, 86}, {76, 59}, 5.6));

        Pose love;
        love.bounce = 4;
        love.eyes_move = false;
        b.both(love, kEyeL, heart(30, 40, 27), 0xee1d2e);
        b.blush(love);
        b.one(love, kMouth, mouth(33, 67, 63, 0, 19));

        Pose wink;
        wink.tilt = -6;
        wink.eyes_move = false;
        b.one(wink, kEyeL, ellipse(30, 40, 4.8, 7));
        b.one(wink, kEyeR, mirrored(squint(30, 41, 9)));
        b.one(wink, kMouth, mouth(33, 69, 62, 0, 12));
        b.one(wink, kIn1, round_rect(54, 76, 16, 19, 7.9), kTongue);

        Pose laugh;
        laugh.bounce = 6;
        laugh.talk = 0.25;
        laugh.eyes_move = false;
        b.squint_eyes(laugh);
        b.one(laugh, kMouth, mouth(25, 75, 56, 0, 32));
        b.one(laugh, kIn1, mouth(36, 64, 79, -9, 6.5), kTongue);

        Pose grin;
        grin.eyes_move = false;
        b.happy_eyes(grin);
        b.teeth(grin, 67, 56, 21);

        Pose cool;
        cool.tilt = 6;
        cool.eyes_move = false;
        b.shades(cool);
        b.one(cool, kMouth, curve({34, 68}, {58, 80}, {71, 61}, 6));
        f.poses = {rest, smile, love, wink, laugh, grin, cool};
        f.emitters = {{Sprite::Heart, 0xee1d2e, 10, 18, -8, -30, 1100, 0, 15, 2}, {Sprite::Heart, 0xee1d2e, 90, 22, 8, -34, 1300, 500, 18, 2},
                      {Sprite::Drop, 0x59b8ea, 16, 44, -16, 20, 800, 0, 14, 4}, {Sprite::Drop, 0x59b8ea, 84, 44, 16, 20, 800, 400, 14, 4}};
    }
    { // Neutral
        Face& f = art.faces[5];
        f.rgb = 0x5590ad;
        f.glance = 5.0;
        Pose rest;
        b.dots(rest, 5, 5);
        b.one(rest, kMouth, line({31, 66}, {69, 66}, 4.4));

        Pose smile = rest;
        smile.tilt = 4;
        b.one(smile, kMouth, curve({34, 63}, {50, 75}, {66, 63}, 4.8));

        Pose sleep = rest;
        sleep.tilt = 7;
        sleep.talk = 0.12;
        sleep.eyes_move = false;
        b.shut_eyes(sleep);
        b.one(sleep, kMouth, ellipse(50, 69, 8, 9.5));

        Pose whistle = rest;
        b.dots(whistle, 5, 5, 30, 36);
        b.one(whistle, kMouth, ellipse(62, 67, 5, 5.5));

        Pose brow = rest;
        brow.tilt = -5;
        b.both(brow, kBrowL, line({21, 28}, {39, 28}, 4.2));
        b.one(brow, kBrowR, curve({60, 25}, {70, 14}, {80, 24}, 4.2));
        b.one(brow, kMouth, line({40, 67}, {62, 64}, 4.6));

        Pose stare = rest;
        b.round_eyes(stare, 11.5, 4.8);
        b.one(stare, kMouth, line({42, 68}, {58, 68}, 4.4));
        f.poses = {rest, smile, sleep, whistle, brow, stare};
        f.emitters = {{Sprite::Zed, kInk, 72, 26, 14, -30, 1500, 0, 14, 2}, {Sprite::Zed, kInk, 72, 26, 20, -26, 1500, 750, 10, 2}};
    }
    { // Sadness
        Face& f = art.faces[6];
        f.rgb = 0x8accdc;
        f.glance = 2.5;
        Pose rest;
        b.dots(rest, 4.8, 5.4, 31, 43);
        b.worried_brows(rest, 27);
        b.one(rest, kMouth, mouth(33, 67, 76, -16, -4));

        Pose bawl = rest;
        bawl.shake = 0.6;
        bawl.talk = 0.15;
        bawl.eyes_move = false;
        b.shut_eyes(bawl, 38);
        b.both(bawl, kBackL, polygon({{12, 98}, {24, 40}, {36, 40}, {34, 98}}), kWhite);
        b.one(bawl, kMouth, mouth(37, 63, 80, -24, 5));
        b.one(bawl, kIn1, mouth(43, 57, 82, -6, 2), kTongue);

        Pose sob = rest;
        sob.shake = 1.0;
        sob.bounce = 2.5;
        sob.talk = 0.2;
        sob.eyes_move = false;
        b.squint_eyes(sob);
        b.one(sob, kMouth, mouth(35, 65, 78, -18, -1));

        Pose pout = rest;
        pout.tilt = -6;
        b.one(pout, kMouth, wave(36, 64, 71, 2.6, 1.5, 4.8));

        Pose puppy = rest;
        b.both(puppy, kEyeL, ellipse(30, 44, 11, 12));
        b.worried_brows(puppy, 23);
        b.one(puppy, kIn1, ellipse(26.5, 39.5, 3.8, 3.8), kWhite);
        b.one(puppy, kIn2, ellipse(66.5, 39.5, 3.8, 3.8), kWhite);
        b.one(puppy, kIn3, ellipse(33.5, 49, 2, 2), kWhite);
        b.one(puppy, kIn4, ellipse(73.5, 49, 2, 2), kWhite);
        puppy.eyes_move = false;
        b.one(puppy, kMouth, curve({42, 72}, {50, 65}, {58, 72}, 4.6));
        f.poses = {rest, bawl, sob, pout, puppy};
        f.emitters = {{Sprite::Drop, kWhite, 22, 52, -2, 50, 1500, 0, 18, -1}, {Sprite::Drop, kWhite, 78, 52, 2, 50, 1800, 800, 18, -1}};
    }
    { // Surprise
        Face& f = art.faces[7];
        f.rgb = 0xf9d65c;
        f.glance = 3.0;
        Pose rest;
        rest.talk = 0.05;
        b.dots(rest, 5, 5, 30, 35);
        b.both(rest, kBrowL, curve({20, 21}, {30, 12}, {40, 20}, 4));
        b.one(rest, kMouth, ellipse(50, 67, 14, 16));

        Pose stare = rest;
        b.round_eyes(stare, 13, 5, 37);
        b.one(stare, kMouth, line({39, 72}, {61, 72}, 4.6));

        Pose gasp = rest;
        gasp.bounce = 6;
        b.round_eyes(gasp, 12, 3.6, 36);
        b.both(gasp, kBrowL, curve({19, 16}, {30, 7}, {41, 15}, 4));
        b.one(gasp, kMouth, ellipse(50, 72, 10, 19));
        b.one(gasp, kIn1, ellipse(50, 84, 6, 4.6), kTongue);

        Pose odd = rest; // one huge eye
        odd.tilt = 7;
        b.one(odd, kEyeL, ellipse(32, 34, 10, 10));
        b.one(odd, kEyeR, ellipse(68, 34, 4.4, 4.4));
        odd.parts[kBrowL].reset();
        b.one(odd, kMouth, ellipse(52, 70, 8, 15));

        Pose dizzy = rest;
        dizzy.tilt = -8;
        dizzy.eyes_move = false;
        b.both(dizzy, kEyeL, cross(30, 37, 10, 5));
        b.one(dizzy, kMouth, ellipse(50, 70, 9, 9));

        Pose wow = rest;
        wow.bounce = 4;
        wow.talk = 0.1;
        b.blush(wow, 0xf7a35c);
        b.one(wow, kMouth, mouth(28, 72, 57, 0, 30));
        b.one(wow, kIn1, mouth(38, 62, 79, -8, 6), kTongue);
        f.poses = {rest, stare, gasp, odd, dizzy, wow};
    }
    return art;
}

const Art& art() {
    static const Art a = build_art();
    return a;
}

// ---------------------------------------------------------------------------------------------------
// Animation, mirrored by faceShapes() in emotion_page.hpp
// ---------------------------------------------------------------------------------------------------
constexpr int kPoseMs = 2600;
constexpr int kMorphMs = 180;
constexpr int kBlinkSlotMs = 1900;
constexpr int kBlinkMs = 200;
constexpr int kGlanceMs = 1300;

int pick(double u, int count) { return static_cast<int>(u * count); }
double ease(double u) {
    u = std::clamp(u, 0.0, 1.0);
    return u * u * (3.0 - 2.0 * u);
}
double mix(double a, double b, double w) { return a + (b - a) * w; }

uint32_t mix_rgb(uint32_t a, uint32_t b, double w) {
    uint32_t out = 0;
    for (int shift = 16; shift >= 0; shift -= 8) {
        const double v = mix(static_cast<double>((a >> shift) & 255u), static_cast<double>((b >> shift) & 255u), w);
        out |= static_cast<uint32_t>(std::floor(v + 0.5)) << shift;
    }
    return out;
}

ArtPoint center_of(const Outline& o) {
    double lx = 1e9, ly = 1e9, hx = -1e9, hy = -1e9;
    for (const ArtPoint& p : o) {
        lx = std::min(lx, p.x);
        hx = std::max(hx, p.x);
        ly = std::min(ly, p.y);
        hy = std::max(hy, p.y);
    }
    return {(lx + hx) / 2.0, (ly + hy) / 2.0};
}

std::string hex(uint32_t rgb) {
    char buf[8];
    std::snprintf(buf, sizeof(buf), "#%06x", static_cast<unsigned>(rgb & 0xffffffu));
    return buf;
}
std::string tenths(double v) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.1f", v);
    std::string s = buf;
    if (s.ends_with(".0")) s.resize(s.size() - 2);
    return s == "-0" ? "0" : s;
}

std::string svg_path(const Outline& o, uint32_t rgb) {
    std::string d = "<path fill=\"" + hex(rgb) + "\" d=\"M";
    for (const ArtPoint& p : o) d += tenths(p.x) + " " + tenths(p.y) + (&p == &o.back() ? "z\"/>" : " ");
    return d;
}

std::string build_svg(size_t index) {
    const Face& face = art().faces[index];
    const Pose& pose = face.poses[0];
    std::string eyes, rest;
    for (size_t s = 0; s < kSlots; ++s) {
        if (!pose.parts[s]) continue;
        (s >= kWhiteL && s <= kEyeR ? eyes : rest) += svg_path(art().pool[pose.parts[s]->outline], pose.parts[s]->rgb);
    }
    return "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 100 100\"><style>.blink{transform-origin:50px 40px;"
           "animation:blink 3.4s infinite}@keyframes blink{0%,93%,100%{transform:scaleY(1)}96%{transform:scaleY(.1)}}</style>"
           "<rect width=\"100\" height=\"100\" rx=\"27\" fill=\"" + hex(face.rgb) + "\"/><g class=\"blink\">" + eyes + "</g>" + rest + "</svg>";
}

std::string build_json() {
    std::string j = "{\"outlines\":[";
    for (const Outline& o : art().pool) {
        j += "[";
        for (const ArtPoint& p : o) j += tenths(p.x) + "," + tenths(p.y) + ",";
        j.back() = ']';
        j += ",";
    }
    j.back() = ']';
    j += ",\"faces\":{";
    for (size_t i = 0; i < kNumEmotions; ++i) {
        const Face& f = art().faces[i];
        j += std::string("\"") + kEmotionNames[i] + "\":{\"color\":" + std::to_string(f.rgb) + ",\"glance\":" + tenths(f.glance) + ",\"poses\":[";
        for (const Pose& p : f.poses) {
            j += "{\"bounce\":" + tenths(p.bounce) + ",\"shake\":" + tenths(p.shake) + ",\"tilt\":" + tenths(p.tilt) +
                 ",\"talk\":" + std::to_string(p.talk) + ",\"eyes\":" + (p.eyes_move ? "1" : "0") + ",\"parts\":[";
            for (const auto& part : p.parts) {
                if (part) {
                    j += "[";
                    j += std::to_string(part->outline) + "," + std::to_string(part->rgb) + "],";
                } else {
                    j += "0,";
                }
            }
            j.back() = ']';
            j += "},";
        }
        j.back() = ']';
        j += ",\"emitters\":[";
        for (const Emitter& e : f.emitters) {
            j += "[";
            j += std::to_string(static_cast<int>(e.sprite)) + "," + std::to_string(e.rgb) + "," + tenths(e.x) + "," + tenths(e.y) + "," +
                 tenths(e.dx) + "," + tenths(e.dy) + "," + std::to_string(e.period_ms) + "," + std::to_string(e.phase_ms) + "," +
                 tenths(e.size) + "," + std::to_string(e.pose) + "],";
        }
        if (j.back() == ',') j.pop_back();
        j += "]},";
    }
    j.back() = '}';
    return j + "}";
}

size_t face_index(int i) { return static_cast<size_t>(std::clamp(i, 0, kNumEmotions - 1)); }

} // namespace

const std::vector<ArtPoint>& sprite(Sprite s) { return art().pool[static_cast<size_t>(s)]; }

ArtShapes face_shapes(int emotion_index, int64_t t_ms, int64_t since_switch_ms) {
    const Face& face = art().faces[face_index(emotion_index)];
    const int64_t t = std::clamp<int64_t>(t_ms, 0, int64_t{1} << 40);
    const double sec = static_cast<double>(t) / 1000.0;
    const auto slot_of = [t](int period) { return static_cast<uint32_t>(t / period); };

    // Which expression, and how far into it (w = 0..1).
    size_t active = 0;
    double w = 0.0;
    {
        const uint32_t slot = slot_of(kPoseMs);
        if (art_noise(slot, 0, 0) < 0.8) {
            active = static_cast<size_t>(1 + pick(art_noise(slot, 1, 0), static_cast<int>(face.poses.size()) - 1));
            const int into = static_cast<int>(t % kPoseMs) - pick(art_noise(slot, 2, 0), 400);
            const int hold = 1200 + pick(art_noise(slot, 3, 0), 900);
            w = ease(static_cast<double>(into) / kMorphMs) * ease(static_cast<double>(hold - into) / kMorphMs);
            // A new face first shows its resting look.
            if (since_switch_ms >= 0 && since_switch_ms < 1000) w *= ease((static_cast<double>(since_switch_ms) - 700.0) / 300.0);
        }
    }
    const Pose& a = face.poses[0];
    const Pose& b = face.poses[active];
    const double eyes = mix(a.eyes_move ? 1.0 : 0.0, b.eyes_move ? 1.0 : 0.0, w);

    double blink = 0.0;
    {
        const uint32_t slot = slot_of(kBlinkSlotMs);
        const int into = static_cast<int>(t % kBlinkSlotMs) - pick(art_noise(slot, 5, 0), kBlinkSlotMs - kBlinkMs);
        if (art_noise(slot, 4, 0) < 0.75 && into >= 0 && into < kBlinkMs) blink = std::sin(kPi * into / kBlinkMs) * eyes;
    }
    double look_x, look_y;
    {
        const uint32_t slot = slot_of(kGlanceMs);
        const double u = ease(static_cast<double>(t % kGlanceMs) / 150.0);
        const auto target = [&](uint32_t s, uint32_t axis) {
            return art_noise(s, 6, 0) < 0.4 ? 0.0 : (art_noise(s, 7, axis) * 2.0 - 1.0) * face.glance;
        };
        look_x = mix(target(slot - 1u, 0), target(slot, 0), u) * eyes;
        look_y = mix(target(slot - 1u, 1), target(slot, 1), u) * eyes * 0.5;
    }
    const double talk = 1.0 + mix(a.talk, b.talk, w) * std::sin(2.0 * kPi * 4.0 * sec);

    // Whole-head motion.
    const double pop = since_switch_ms >= 0 && since_switch_ms < 900
                           ? 1.0 - 0.45 * std::exp(-7.0 * static_cast<double>(since_switch_ms) / 1000.0) *
                                       std::cos(14.0 * static_cast<double>(since_switch_ms) / 1000.0)
                           : 1.0;
    const double hop = std::abs(std::sin(kPi * 2.2 * sec));
    const double bounce = mix(a.bounce, b.bounce, w);
    const double breath = 0.012 * std::sin(sec * 2.4) + 0.006 * bounce * (hop - 0.6);
    const double sx = pop * (1.0 - breath), sy = pop * (1.0 + breath);
    const double angle = (mix(a.tilt, b.tilt, w) + 1.6 * std::sin(sec * 1.3)) * kPi / 180.0;
    const double ca = std::cos(angle), sa = std::sin(angle);
    const double ox = 50.0 + mix(a.shake, b.shake, w) * std::sin(2.0 * kPi * 9.0 * sec);
    const double oy = 50.0 - bounce * hop;
    const auto place = [&](double x, double y) {
        x = (x - 50.0) * sx;
        y = (y - 50.0) * sy;
        return ArtPoint{ox + x * ca - y * sa, oy + x * sa + y * ca};
    };

    ArtShapes out;
    ArtShape body{0xff000000u | face.rgb, {}};
    for (const ArtPoint& p : sprite(Sprite::Body)) body.points.push_back(place(p.x + 50.0, p.y + 50.0));
    out.push_back(std::move(body));

    for (size_t s = 0; s < kSlots; ++s) {
        const auto& pa = a.parts[s];
        const auto& pb = b.parts[s];
        if ((!pa && !pb) || (!pa && w <= 0.0) || (!pb && w >= 1.0)) continue;
        const Outline& qa = art().pool[(pa ? pa : pb)->outline];
        const Outline& qb = art().pool[(pb ? pb : pa)->outline];
        // A part that only one of the two has grows out of its own center.
        const double grow = !pa ? w : !pb ? 1.0 - w : 1.0;
        const ArtPoint ma = center_of(qa), mb = center_of(qb);
        const ArtPoint mid{mix(ma.x, mb.x, w), mix(ma.y, mb.y, w)};
        const bool eye = s >= kWhiteL && s <= kEyeR, pupil = s == kEyeL || s == kEyeR, lips = s >= kMouth && s <= kIn5;
        const double tall = grow * (eye ? 1.0 - 0.9 * blink : 1.0) * (lips ? talk : 1.0);
        ArtShape shape{0xff000000u | mix_rgb((pa ? pa : pb)->rgb, (pb ? pb : pa)->rgb, w), {}};
        shape.points.reserve(qa.size());
        for (size_t i = 0; i < qa.size(); ++i) {
            const double x = mix(qa[i].x, qb[i].x, w), y = mix(qa[i].y, qb[i].y, w);
            shape.points.push_back(place(mid.x + (x - mid.x) * grow + (pupil ? look_x : 0.0),
                                         mid.y + (y - mid.y) * tall + (pupil ? look_y : 0.0)));
        }
        out.push_back(std::move(shape));
    }

    for (size_t i = 0; i < face.emitters.size(); ++i) {
        const Emitter& e = face.emitters[i];
        const double gate = e.pose < 0 ? 1.0 : static_cast<size_t>(e.pose) == active ? w : 0.0;
        const int64_t shifted = t + e.phase_ms;
        const uint32_t slot = static_cast<uint32_t>(shifted / e.period_ms), item = 20 + static_cast<uint32_t>(i);
        if (gate <= 0.0 || art_noise(slot, item, 0) < 0.2) continue;
        const double u = static_cast<double>(shifted % e.period_ms) / e.period_ms;
        const double size = gate * e.size / 100.0 * std::min({1.0, u * 5.0, (1.0 - u) * 4.0}) * (0.75 + 0.5 * art_noise(slot, item, 1));
        const double x = e.x + e.dx * u + (art_noise(slot, item, 2) - 0.5) * 6.0, y = e.y + e.dy * u * (0.6 + 0.4 * u);
        ArtShape shape{0xff000000u | e.rgb, {}};
        for (const ArtPoint& p : sprite(e.sprite)) shape.points.push_back({x + p.x * size, y + p.y * size});
        out.push_back(std::move(shape));
    }
    return out;
}

std::string_view emotion_svg(std::string_view emotion) {
    static const std::array<std::string, kNumEmotions> svgs = [] {
        std::array<std::string, kNumEmotions> a;
        for (size_t i = 0; i < a.size(); ++i) a[i] = build_svg(i);
        return a;
    }();
    for (size_t i = 0; i < svgs.size(); ++i) {
        if (emotion == kEmotionNames[i]) return svgs[i];
    }
    return R"(<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"></svg>)";
}

std::string_view flat_art_json() {
    static const std::string json = build_json();
    return json;
}

} // namespace ofe
