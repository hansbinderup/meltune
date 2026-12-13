#pragma once

/* comparing data sets in the unit tests */

#include "helpers.h"

#include <catch2/catch_test_macros.hpp>

namespace test {

/* every position, coefficient, group instance and complexity coefficient is the same */
inline void requireSamePositions(const meltune::Dataset& a, const meltune::Dataset& b)
{
    REQUIRE(a.size() == b.size());
    REQUIRE(a.coefficients.size() == b.coefficients.size());
    REQUIRE(a.instances.size() == b.instances.size());
    REQUIRE(a.groupCoefficients.size() == b.groupCoefficients.size());
    REQUIRE(a.complexityCoefficients.size() == b.complexityCoefficients.size());

    for (size_t i = 0; i < a.size(); i++) {
        REQUIRE(a.result[i] == b.result[i]);
        REQUIRE(a.mgFactor[i] == b.mgFactor[i]);
        REQUIRE(a.egFactor[i] == b.egFactor[i]);
        REQUIRE(a.offset[i] == b.offset[i]);
        REQUIRE(a.staticEval[i] == b.staticEval[i]);
        REQUIRE((a.score[i] == b.score[i] || (std::isnan(a.score[i]) && std::isnan(b.score[i]))));
        REQUIRE(a.begin[i + 1] == b.begin[i + 1]);
        REQUIRE(a.instanceBegin[i + 1] == b.instanceBegin[i + 1]);
        REQUIRE(a.complexityBegin[i + 1] == b.complexityBegin[i + 1]);
    }
    for (size_t i = 0; i < a.coefficients.size(); i++) {
        REQUIRE(a.coefficients[i].index == b.coefficients[i].index);
        REQUIRE(a.coefficients[i].weight == b.coefficients[i].weight);
    }
    for (size_t i = 0; i < a.instances.size(); i++) {
        REQUIRE(a.instances[i].group == b.instances[i].group);
        REQUIRE(a.instances[i].sign == b.instances[i].sign);
        REQUIRE(a.instances[i].begin == b.instances[i].begin);
        REQUIRE(a.instances[i].end == b.instances[i].end);
    }
    for (size_t i = 0; i < a.groupCoefficients.size(); i++) {
        REQUIRE(a.groupCoefficients[i].index == b.groupCoefficients[i].index);
        REQUIRE(a.groupCoefficients[i].weight == b.groupCoefficients[i].weight);
    }
    for (size_t i = 0; i < a.complexityCoefficients.size(); i++) {
        REQUIRE(a.complexityCoefficients[i].index == b.complexityCoefficients[i].index);
        REQUIRE(a.complexityCoefficients[i].weight == b.complexityCoefficients[i].weight);
    }
}

}
