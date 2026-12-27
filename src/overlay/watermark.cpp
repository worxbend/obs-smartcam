#include "overlay/watermark.hpp"

#include "overlay/watermark_outlines.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <utility>
#include <vector>

namespace ofe {

namespace {

constexpr size_t kMaxName = 32;
constexpr double kPad = 14.0;
constexpr double kLogoSize = 72.0;
constexpr double kPlateRadius = 20.0;

// 0xAARRGGBB. The frame and the penguin keep the colors of the SVG file.
constexpr uint32_t kPlate = 0xb4101014;
constexpr uint32_t kInk = 0xfff6f6f8;
constexpr uint32_t kNameInk = 0xffdcdde3;
constexpr uint32_t kLogoGray = 0xff3e3d42;
constexpr uint32_t kLogoDark = 0xff1d1d1f;
constexpr double kOpacity = 0.9;

// Reads the outline at `data` and moves `data` behind it. The contours become one polygon: lines there
// and back again connect them, which enclose nothing.
std::vector<ArtPoint> read_outline(const int16_t*& data, double scale, double ox, double oy) {
    std::vector<ArtPoint> out;
    for (int contours = *data++; contours > 0; --contours) {
        const size_t first = out.size();
        for (int n = *data++; n > 0; --n, data += 2) out.push_back({ox + data[0] * scale, oy + data[1] * scale});
        out.push_back(out[first]);
        if (first > 0) out.push_back(out[0]);
    }
    return out;
}

bool printable(char c) { return c >= ' ' && c <= '~'; }

// Adds the text with its baseline at y, and returns where it ends.
double add_text(ArtShapes& shapes, std::string_view text, double x, double y, double size, uint32_t color) {
    const double scale = size / 1000.0;
    for (const char c : text) {
        const int16_t* data = kGlyphOutlines;
        for (char at = ' '; at < (printable(c) ? c : '?'); ++at) {
            ++data;
            read_outline(data, 0.0, 0.0, 0.0);
        }
        const double advance = *data++ * scale;
        std::vector<ArtPoint> points = read_outline(data, scale, x, y);
        if (!points.empty()) shapes.push_back({color, std::move(points)});
        x += advance;
    }
    return x;
}

std::vector<ArtPoint> rounded_rect(double x, double y, double w, double h, double r) {
    constexpr int kSteps = 8;
    std::vector<ArtPoint> out;
    for (int corner = 0; corner < 4; ++corner) {
        const double cx = corner == 1 || corner == 2 ? x + w - r : x + r;
        const double cy = corner >= 2 ? y + h - r : y + r;
        for (int i = 0; i <= kSteps; ++i) {
            const double a = (corner + 2 + static_cast<double>(i) / kSteps) * 1.5707963267948966;
            out.push_back({cx + r * std::cos(a), cy + r * std::sin(a)});
        }
    }
    return out;
}

// One printable ASCII character for each character of UTF-8 text, and none for control characters.
std::string to_ascii(std::string_view text) {
    std::string out;
    for (const char c : text) {
        const auto byte = static_cast<unsigned char>(c);
        if (printable(c)) out += c;
        else if (byte >= 0xC0) out += '?'; // the bytes after it are below 0xC0
    }
    return out;
}

// The value of a shell assignment: plain, 'single' or "double" quoted with backslash escapes.
std::string unquote(std::string_view raw) {
    std::string out;
    char quote = '\0';
    for (size_t i = 0; i < raw.size(); ++i) {
        const char c = raw[i];
        if (quote == '\0' && (c == '"' || c == '\'')) quote = c;
        else if (c == quote) quote = '\0';
        else if (c == '\\' && quote != '\'' && i + 1 < raw.size()) out += raw[++i];
        else out += c;
    }
    return out;
}

std::string_view trim(std::string_view s) {
    const size_t first = s.find_first_not_of(" \t\r");
    return first == std::string_view::npos ? std::string_view{} : s.substr(first, s.find_last_not_of(" \t\r") - first + 1);
}

} // namespace

Watermark make_watermark(std::string_view distribution) {
    std::string name = to_ascii(distribution);
    if (name.size() > kMaxName) name = name.substr(0, kMaxName - 3) + "...";

    ArtShapes art;
    const auto logo = [](double v) { return kPad + v * kLogoSize / 495.0; };
    const auto polygon = [&](uint32_t color, std::vector<ArtPoint> points) {
        for (ArtPoint& p : points) p = {logo(p.x), logo(p.y)};
        art.push_back({color, std::move(points)});
    };
    // The logo is almost black, so it lies on a light tile to show on dark pictures. The right half of the
    // frame reaches under the left one: without that, a thin line would show between them.
    polygon(kInk, {{-20, -20}, {515, -20}, {515, 515}, {-20, 515}});
    polygon(kLogoDark, {{237, 0}, {495, 0}, {495, 495}, {237, 495}, {237, 455}, {455, 455}, {455, 40}, {237, 40}});
    polygon(kLogoGray, {{247.5, 0}, {0, 0}, {0, 495}, {247.5, 495}, {247.5, 455}, {40, 455}, {40, 40}, {247.5, 40}});
    const int16_t* tux = kTuxOutline;
    art.push_back({kLogoDark, read_outline(tux, kLogoSize / 4950.0, kPad, kPad)});

    const double text_x = 2 * kPad + kLogoSize;
    const double title_end = add_text(art, "Linux camera", text_x, 45.0, 29.0, kInk);
    const double name_end = add_text(art, name, text_x, 78.0, 23.0, kNameInk);
    Watermark mark;
    mark.width = std::max(title_end, name_end) + kPad + 4.0;
    mark.shapes.push_back({kPlate, rounded_rect(0, 0, mark.width, 100, kPlateRadius)});
    mark.shapes.insert(mark.shapes.end(), art.begin(), art.end());
    for (ArtShape& s : mark.shapes) {
        s.group = 1;
        s.opacity = kOpacity;
    }
    return mark;
}

std::string watermark_svg(const Watermark& mark) {
    if (mark.shapes.empty()) return "";
    char buf[160];
    std::snprintf(buf, sizeof(buf), R"(<svg xmlns="http://www.w3.org/2000/svg" width="%.0f" height="100" viewBox="0 0 %.2f 100"><g opacity="%.2f">)",
                  mark.width, mark.width, mark.shapes[0].opacity);
    std::string out = buf;
    for (const ArtShape& s : mark.shapes) {
        std::snprintf(buf, sizeof(buf), R"(<path fill="#%06x" fill-opacity="%.3f" d=")", s.argb & 0xffffffu, (s.argb >> 24) / 255.0);
        out += buf;
        char command = 'M';
        for (const ArtPoint& p : s.points) {
            std::snprintf(buf, sizeof(buf), "%c%.2f %.2f", command, p.x, p.y);
            out += buf;
            command = 'L';
        }
        out += R"(Z"/>)"; // the default fill rule, nonzero, gives what fill_shapes() draws
    }
    return out + "</g></svg>";
}

void draw_watermark(uint8_t* rgb, int width, int height, const Watermark& mark) {
    if (mark.shapes.empty()) return;
    const double scale = std::min(0.09 * height / 100.0, 0.45 * width / mark.width);
    const double margin = 0.03 * std::min(width, height);
    fill_shapes(rgb, width, height, mark.shapes, scale,
                std::round(width - margin - mark.width * scale), std::round(height - margin - 100.0 * scale));
}

std::string parse_os_release(std::string_view text) {
    std::string pretty, name;
    while (!text.empty()) {
        const size_t end = std::min(text.find('\n'), text.size());
        const std::string_view line = trim(text.substr(0, end));
        text.remove_prefix(std::min(end + 1, text.size()));
        const size_t eq = line.find('=');
        if (eq == std::string_view::npos) continue;
        const std::string_view key = line.substr(0, eq);
        if (key != "PRETTY_NAME" && key != "NAME") continue;
        const std::string value = to_ascii(unquote(line.substr(eq + 1)));
        (key == "NAME" ? name : pretty) = trim(value);
    }
    return (pretty.empty() ? name : pretty).substr(0, 256);
}

std::string distribution_name() {
    for (const char* path : {"/etc/os-release", "/usr/lib/os-release"}) {
        std::ifstream in(path, std::ios::binary);
        std::string text(size_t{64} * 1024, '\0'); // the real ones have less than 1 KB
        in.read(text.data(), static_cast<std::streamsize>(text.size()));
        text.resize(static_cast<size_t>(std::max<std::streamsize>(0, in.gcount())));
        if (std::string name = parse_os_release(text); !name.empty()) return name;
    }
    return "Linux";
}

} // namespace ofe
