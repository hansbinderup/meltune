/* engine side spsa parameters - built twice: as a normal build and with MELTUNE_SPSA */

#include "meltune/spsa.h"
#include "meltune/tunable.h"

#include <catch2/catch_test_macros.hpp>

#define TEST_TUNABLES(X)              \
    X(rfpMargin, int, 81, 0, 150, 10) \
    X(lmrDivisor, int16_t, 220, 100, 400, 15)

namespace params {
MELTUNE_DECLARE_TUNABLES(TEST_TUNABLES)
inline constexpr auto s_tunables = MELTUNE_TUNABLE_INFOS(TEST_TUNABLES);
}

TEST_CASE("tunables describe themselves", "[tunable]")
{
    const auto lines = meltune::uciOptionLines(params::s_tunables);
    REQUIRE(lines.size() == 2);
    CHECK(lines[0] == "option name rfpMargin type spin default 81 min 0 max 150");
    CHECK(lines[1] == "option name lmrDivisor type spin default 220 min 100 max 400");

    const auto input = meltune::openBenchInput(params::s_tunables);
    CHECK(input.starts_with("rfpMargin, int, 81.0, 0.0, 150.0, 10, 0.002\n"));

    /* what the engine prints is what meltune spsa reads */
    const auto parsed = meltune::spsa::parseOpenBenchInput(input);
    REQUIRE(parsed.size() == 2);
    CHECK(parsed[1].name == "lmrDivisor");
    CHECK(parsed[1].value == 220.0);
    CHECK(parsed[1].cEnd == 15.0);
}

TEST_CASE("unknown names are not set", "[tunable]")
{
    CHECK_FALSE(meltune::setTunable(params::s_tunables, "nullMoveMargin", "3"));
}

#ifdef MELTUNE_SPSA

TEST_CASE("spsa builds: parameters can be set over uci", "[tunable]")
{
    CHECK(meltune::setTunable(params::s_tunables, "lmrDivisor", "300"));
    CHECK(params::lmrDivisor == 300);

    CHECK(meltune::setTunable(params::s_tunables, "rfpMargin", "999"));
    CHECK(params::rfpMargin == 150); /* clamped */

    CHECK_FALSE(meltune::setTunable(params::s_tunables, "rfpMargin", "abc"));
    CHECK(params::rfpMargin == 150);
}

#else

TEST_CASE("normal builds: parameters are compile time constants", "[tunable]")
{
    STATIC_REQUIRE(params::rfpMargin == 81);
    STATIC_REQUIRE(params::lmrDivisor == 220);
    CHECK_FALSE(meltune::setTunable(params::s_tunables, "rfpMargin", "100"));
}

#endif
