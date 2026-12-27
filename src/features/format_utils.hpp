#pragma once

#include "features/geometry.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <string>
#include <string_view>

namespace ofe {

inline std::string trim(std::string_view sv) {
    size_t a = 0;
    while (a < sv.size() && std::isspace(static_cast<unsigned char>(sv[a]))) {
        ++a;
    }
    size_t b = sv.size();
    while (b > a && std::isspace(static_cast<unsigned char>(sv[b - 1]))) {
        --b;
    }
    return std::string(sv.substr(a, b - a));
}

inline std::string to_lower(std::string_view sv) {
    std::string out(sv);
    for (char& c : out) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return out;
}

inline float sanitize_finite(float v, float fallback = 0.0f) {
    if (!std::isfinite(v)) {
        return fallback;
    }
    return (v == 0.0f) ? 0.0f : v;
}

inline float clamp_finite(float v, float lo, float hi, float fallback) {
    if (!std::isfinite(v)) {
        return std::clamp(fallback, lo, hi);
    }
    return std::clamp(v, lo, hi);
}

inline int64_t saturating_add_i64(int64_t a, int64_t b) {
    if (b > 0 && a > std::numeric_limits<int64_t>::max() - b) {
        return std::numeric_limits<int64_t>::max();
    }
    if (b < 0 && a < std::numeric_limits<int64_t>::min() - b) {
        return std::numeric_limits<int64_t>::min();
    }
    return a + b;
}

inline int64_t saturating_sub_i64(int64_t a, int64_t b) {
    if (b < 0 && a > std::numeric_limits<int64_t>::max() + b) {
        return std::numeric_limits<int64_t>::max();
    }
    if (b > 0 && a < std::numeric_limits<int64_t>::min() + b) {
        return std::numeric_limits<int64_t>::min();
    }
    return a - b;
}

inline std::ostringstream make_json_stream(int precision = 4) {
    std::ostringstream os;
    os.imbue(std::locale::classic());
    os << std::fixed << std::setprecision(precision);
    return os;
}

inline std::string format_fixed(float value, int decimals) {
    std::ostringstream os = make_json_stream(decimals);
    os << value;
    return os.str();
}

inline void write_json_string(std::ostringstream& os, std::string_view sv) {
    static constexpr char kHex[] = "0123456789abcdef";
    os << '"';
    for (char c : sv) {
        const unsigned char uc = static_cast<unsigned char>(c);
        switch (uc) {
            case '"': os << "\\\""; break;
            case '\\': os << "\\\\"; break;
            case '\n': os << "\\n"; break;
            case '\r': os << "\\r"; break;
            case '\t': os << "\\t"; break;
            default:
                if (uc < 0x20) {
                    os << "\\u00" << kHex[(uc >> 4) & 0x0F] << kHex[uc & 0x0F];
                } else {
                    os << c;
                }
                break;
        }
    }
    os << '"';
}

inline void write_box_json(std::ostringstream& os, const NormalizedBox& box) {
    os << "{\"valid\":" << (box.valid ? "true" : "false")
       << ",\"x\":" << sanitize_finite(box.x)
       << ",\"y\":" << sanitize_finite(box.y)
       << ",\"w\":" << sanitize_finite(box.w)
       << ",\"h\":" << sanitize_finite(box.h)
       << "}";
}

inline bool parse_strict_int(std::string_view val, int& out) {
    if (val.empty()) {
        return false;
    }
    int parsed = 0;
    const char* const begin = val.data();
    const char* const end = begin + val.size();
    const auto [ptr, ec] = std::from_chars(begin, end, parsed, 10);
    if (ec != std::errc{} || ptr != end) {
        return false;
    }
    out = parsed;
    return true;
}

inline bool parse_strict_int64(std::string_view val, int64_t& out) {
    if (val.empty()) {
        return false;
    }
    int64_t parsed = 0;
    const char* const begin = val.data();
    const char* const end = begin + val.size();
    const auto [ptr, ec] = std::from_chars(begin, end, parsed, 10);
    if (ec != std::errc{} || ptr != end) {
        return false;
    }
    out = parsed;
    return true;
}

inline bool parse_strict_float(std::string_view val, float& out) {
    if (val.empty()) {
        return false;
    }
    float parsed = 0.0f;
    const char* const begin = val.data();
    const char* const end = begin + val.size();
    const auto [ptr, ec] = std::from_chars(begin, end, parsed, std::chars_format::general);
    if (ec != std::errc{} || ptr != end || !std::isfinite(parsed)) {
        return false;
    }
    out = parsed;
    return true;
}

} // namespace ofe
