#pragma once

#include <cstdlib>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>
#include <type_traits>

// CHECK(condition) ends the test program when the condition is false. For a single comparison it also
// prints both sides; the parts of && and || are not printed.
#define CHECK(cond) check::verify(check::Start{} <= cond, #cond, __FILE__, __LINE__, __PRETTY_FUNCTION__)

// "Start <= a == b" is parsed as "(Start <= a) == b", which is how both sides are caught. Inside the
// templates a literal like 3 is a plain int, so comparing it with a size_t would warn here only.
#pragma GCC diagnostic ignored "-Wparentheses"
#pragma GCC diagnostic ignored "-Wsign-compare"

namespace check {

template <typename T>
void print(std::ostream& os, const T& v) {
    if constexpr (std::is_same_v<T, bool>) os << (v ? "true" : "false");
    else if constexpr (std::is_null_pointer_v<T>) os << "nullptr";
    else if constexpr (std::is_enum_v<T>) os << "enum " << +static_cast<std::underlying_type_t<T>>(v);
    else if constexpr (std::is_floating_point_v<T>) (os.precision(std::numeric_limits<T>::max_digits10), os << v);
    else if constexpr (std::is_integral_v<T>) os << +v; // also uint8_t as a number
    else if constexpr (std::is_pointer_v<T>) os << (v ? "pointer" : "nullptr");
    else if constexpr (std::is_convertible_v<const T&, std::string_view>) os << '"' << std::string_view(v) << '"';
    else if constexpr (requires { v.has_value(); *v; }) v ? print(os, *v) : void(os << "nullopt");
    else if constexpr (requires { os << v; }) os << v;
    else if constexpr (requires { v.size(); v.begin(); }) {
        os << v.size() << " elements {";
        size_t shown = 0;
        for (const auto& item : v) {
            if (shown++ == 16) { os << " ..."; break; }
            print(os << ' ', item);
        }
        os << " }";
    } else os << "(not printable)";
}

template <typename L, typename R>
struct Comparison {
    bool ok;
    const L& left;
    const char* op;
    const R& right;
    explicit operator bool() const { return ok; }
};

template <typename L>
struct Left {
    const L& left;
    explicit operator bool() const { return static_cast<bool>(left); }
#define CHECK_OPERATOR(op) \
    template <typename R> Comparison<L, R> operator op(const R& right) const { return {static_cast<bool>(left op right), left, #op, right}; }
    CHECK_OPERATOR(==) CHECK_OPERATOR(!=) CHECK_OPERATOR(<) CHECK_OPERATOR(<=) CHECK_OPERATOR(>) CHECK_OPERATOR(>=)
#undef CHECK_OPERATOR
};

struct Start {
    template <typename L> Left<L> operator<=(const L& left) const { return {left}; }
};

[[noreturn]] inline void fail(const std::string& values, const char* cond, const char* file, int line, const char* function) {
    std::ostringstream os; // one write, so that threads do not mix their lines
    os << "FAIL at " << file << ":" << line << ": " << cond << "\n" << values << "  in " << function << "\n";
    std::cerr << os.str();
    std::exit(1);
}

template <typename T>
void verify(const T& result, const char* cond, const char* file, int line, const char* function) {
    if (static_cast<bool>(result)) return;
    std::ostringstream values;
    if constexpr (requires { result.op; }) {
        print(values << "  values: ", result.left);
        print(values << ' ' << result.op << ' ', result.right);
        values << "\n";
    }
    fail(values.str(), cond, file, line, function);
}

} // namespace check
