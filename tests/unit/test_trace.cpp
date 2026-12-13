/* the engine side of meltune: trace macros, term infos and the layout */

#define MELTUNE_TRACING
#include "helpers.h"
#include "meltune/trace.h"

#include <catch2/catch_test_macros.hpp>

bool traceDisabledRunsCode(); /* test_trace_disabled.cpp - built without MELTUNE_TRACING */

TEST_CASE("MELTUNE_TRACE keeps its code when tracing", "[trace]")
{
    int traced = 0;
    MELTUNE_TRACE(traced = 1;)
    CHECK(traced == 1);
}

TEST_CASE("MELTUNE_TRACE removes its code in normal builds", "[trace]")
{
    CHECK_FALSE(traceDisabledRunsCode());
}

TEST_CASE("term infos describe the term list", "[trace]")
{
    constexpr auto infos = MELTUNE_TERM_INFOS(TEST_LINEAR_TERMS);
    STATIC_REQUIRE(infos.size() == 2);
    STATIC_REQUIRE(meltune::countParameters(infos) == 12);
    CHECK(infos[0].name == "material");
    CHECK(infos[0].size == 4);
    CHECK(infos[1].name == "bonus");
    CHECK(infos[1].size == 8);
}

TEST_CASE("a trace is a flat array in term list order", "[trace]")
{
    test::LinearTrace trace {};
    trace.material[0] = 3;
    trace.bonus[1] = -2;

    const auto flat = meltune::flatTrace(trace);
    REQUIRE(flat.size() == 12);
    CHECK(flat[0] == 3);
    CHECK(flat[5] == -2);
    STATIC_REQUIRE(sizeof(test::LinearTrace) == 12 * sizeof(int16_t));
}

TEST_CASE("layouts give tables their offsets and parameters their names", "[trace][layout]")
{
    constexpr auto infos = MELTUNE_TERM_INFOS(TEST_LINEAR_TERMS);
    auto layout = meltune::Layout::fromInfos(infos);

    REQUIRE(layout.parameters() == 12);
    CHECK(layout.tables[0].offset == 0);
    CHECK(layout.tables[1].offset == 4);
    CHECK(layout.current.size() == 24);

    CHECK(layout.parameterName(0) == "material[0]");
    CHECK(layout.parameterName(5) == "bonus[1]");
    CHECK(layout.parameterName(99) == "?");

    layout.setCurrent(5, 10.0, 20.0);
    CHECK(layout.current[5] == 10.0);
    CHECK(layout.current[12 + 5] == 20.0);
}

TEST_CASE("single entry tables are named without an index", "[trace][layout]")
{
    constexpr auto infos = MELTUNE_TERM_INFOS(TEST_COMPLEXITY_TERMS);
    const auto layout = meltune::Layout::fromInfos(infos);
    CHECK(layout.parameterName(4) == "complexityPawns");
}

TEST_CASE("layouts refuse more than 65536 parameters", "[trace][layout]")
{
    const std::array<meltune::TermInfo, 2> infos { meltune::TermInfo { "a", 40000 }, meltune::TermInfo { "b", 40000 } };
    CHECK_THROWS(meltune::Layout::fromInfos(infos));
}
