/* meltune tunable test: built twice, with and without MELTUNE_SPSA */

#include "meltune/tunable.h"

#include <cstdio>

#define TEST_TUNABLES(X)              \
    X(rfpMargin, int, 81, 0, 150, 10) \
    X(lmrDivisor, int16_t, 220, 100, 400, 15)

namespace params {
MELTUNE_DECLARE_TUNABLES(TEST_TUNABLES)
inline constexpr auto s_tunables = MELTUNE_TUNABLE_INFOS(TEST_TUNABLES);
}

int main()
{
    int failures = 0;
    const auto check = [&](bool ok, const char* what) {
        std::printf("%s %s\n", ok ? "[ok]  " : "[FAIL]", what);
        failures += !ok;
    };

    check(meltune::uciOptionLines(params::s_tunables)[0] == "option name rfpMargin type spin default 81 min 0 max 150", "uci option line");
    check(meltune::openBenchInput(params::s_tunables).starts_with("rfpMargin, int, 81.0, 0.0, 150.0, 10, 0.002\n"), "openbench input");

#ifdef MELTUNE_SPSA
    check(meltune::setTunable(params::s_tunables, "lmrDivisor", "300") && params::lmrDivisor == 300, "spsa build: parameters can be set");
    check(meltune::setTunable(params::s_tunables, "rfpMargin", "999") && params::rfpMargin == 150, "spsa build: values are clamped");
#else
    static_assert(params::rfpMargin == 81, "normal build: parameters are constexpr");
    check(!meltune::setTunable(params::s_tunables, "rfpMargin", "100"), "normal build: parameters can't be set");
#endif

    return failures == 0 ? 0 : 1;
}
