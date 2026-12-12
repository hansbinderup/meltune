#pragma once

/*
 * meltune - engine side helper for SPSA tunable parameters (search margins, reductions, ...)
 *
 * declare the parameters once:
 *
 *   #define MY_TUNABLES(X)                     \
 *       X(rfpMargin, int, 81, 0, 150, 10)      \
 *       X(lmrDivisor, int, 220, 100, 400, 15)
 *       //  name,  type, value, min, max, c_end
 *
 *   namespace params {
 *   MELTUNE_DECLARE_TUNABLES(MY_TUNABLES)
 *   inline constexpr auto s_tunables = MELTUNE_TUNABLE_INFOS(MY_TUNABLES);
 *   }
 *
 * normal builds: every parameter is a constexpr constant, so the search is compiled exactly as if
 * the values were written inline. builds with MELTUNE_SPSA defined: the parameters are mutable
 * and the engine exposes them as UCI options:
 *
 *   // "uci":       for (auto& line : meltune::uciOptionLines(params::s_tunables)) print(line);
 *   // "setoption": meltune::setTunable(params::s_tunables, name, value);
 *   // OpenBench:   print(meltune::openBenchInput(params::s_tunables));
 *
 * 'meltune spsa --engine <engine>' then finds the parameters through the UCI options.
 */

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <format>
#include <string>
#include <string_view>
#include <vector>

namespace meltune {

struct TunableInfo {
    std::string_view name;
    int64_t value; /* the value in the source - the default */
    int64_t min;
    int64_t max;
    double cEnd;
    double rEnd;
    void (*set)(int64_t); /* nullptr in normal builds */
};

template<size_t N>
std::vector<std::string> uciOptionLines(const std::array<TunableInfo, N>& infos)
{
    std::vector<std::string> lines;
    for (const auto& t : infos) {
        lines.push_back(std::format("option name {} type spin default {} min {} max {}", t.name, t.value, t.min, t.max));
    }
    return lines;
}

/* returns false if the name isn't a tunable (or the build isn't an SPSA build) */
template<size_t N>
bool setTunable(const std::array<TunableInfo, N>& infos, std::string_view name, std::string_view value)
{
    for (const auto& t : infos) {
        if (t.name == name && t.set) {
            int64_t v = 0;
            const auto [ptr, ec] = std::from_chars(value.data(), value.data() + value.size(), v);
            if (ec != std::errc()) {
                return false;
            }
            t.set(std::clamp(v, t.min, t.max));
            return true;
        }
    }
    return false;
}

/* the OpenBench SPSA input - also what 'meltune spsa --params' reads */
template<size_t N>
std::string openBenchInput(const std::array<TunableInfo, N>& infos)
{
    std::string out;
    for (const auto& t : infos) {
        out += std::format("{}, int, {}.0, {}.0, {}.0, {}, {}\n", t.name, t.value, t.min, t.max, t.cEnd, t.rEnd);
    }
    return out;
}

}

#ifdef MELTUNE_SPSA
#define MELTUNE_DETAIL_TUNABLE(name, type, value, min, max, cEnd) inline type name = value;
#define MELTUNE_DETAIL_SETTER(name) [](int64_t v) { name = static_cast<decltype(name)>(v); }
#else
#define MELTUNE_DETAIL_TUNABLE(name, type, value, min, max, cEnd) inline constexpr type name = value;
#define MELTUNE_DETAIL_SETTER(name) nullptr
#endif

#define MELTUNE_DETAIL_TUNABLE_INFO(name, type, value, min, max, cEnd) \
    ::meltune::TunableInfo { #name, value, min, max, cEnd, 0.002, MELTUNE_DETAIL_SETTER(name) },

/* declares the parameters in the current namespace */
#define MELTUNE_DECLARE_TUNABLES(LIST) LIST(MELTUNE_DETAIL_TUNABLE)

/* names, ranges and setters of the parameters - use it in the namespace the parameters are declared in */
#define MELTUNE_TUNABLE_INFOS(LIST) std::to_array<::meltune::TunableInfo>({ LIST(MELTUNE_DETAIL_TUNABLE_INFO) })
