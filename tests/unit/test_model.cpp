/* the model: evaluation, derivatives, losses, gradients, K, statistics */

#include "helpers.h"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

using Catch::Approx;

namespace {

bool derivativesMatch(const meltune::Dataset& data, const meltune::Parameters& params, size_t positions, double h = 1e-4)
{
    for (size_t i = 0; i < positions && i < data.size(); i++) {
        const auto numeric = test::numericDerivative(data, i, params, h);
        const auto analytic = test::analyticDerivative(data, i, params);
        for (size_t j = 0; j < params.size(); j++) {
            if (std::abs(numeric[j] - analytic[j]) > 1e-3 * std::max(1.0, std::abs(numeric[j]))) {
                UNSCOPED_INFO("position " << i << " parameter " << j << ": numeric " << numeric[j] << " analytic " << analytic[j]);
                return false;
            }
        }
    }
    return true;
}

}

TEST_CASE("sigmoid maps evaluations to expected scores", "[model]")
{
    CHECK(meltune::sigmoid(1.0, 0.0) == 0.5);
    CHECK(meltune::sigmoid(1.0, 400.0) == Approx(1.0 / (1.0 + std::exp(-1.0))));
    CHECK(meltune::sigmoid(2.0, -200.0) == Approx(1.0 - meltune::sigmoid(2.0, 200.0)));
}

TEST_CASE("loss derivatives are the derivatives of the losses", "[model]")
{
    const double K = 1.3;
    for (const auto loss : { meltune::Loss::Mse, meltune::Loss::Bce }) {
        for (const double target : { 0.0, 0.3, 1.0 }) {
            for (const double E : { -250.0, 0.0, 80.0 }) {
                const double h = 1e-3;
                const auto at = [&](double e) { return meltune::lossOf(loss, target, meltune::sigmoid(K, e)); };
                const double numeric = (at(E + h) - at(E - h)) / (2.0 * h);
                CHECK(meltune::lossDerivative(loss, K, target, meltune::sigmoid(K, E)) == Approx(numeric).margin(1e-9));
            }
        }
    }
}

TEST_CASE("the evaluation reproduces the generating evaluation", "[model]")
{
    for (auto&& [data, hidden] : { test::linearDataset(500), test::groupDataset(500), test::complexityDataset(500) }) {
        const auto check = meltune::checkTraces(data);
        CHECK(check.maxDeviation < 0.01);
        CHECK(check.averageDeviation < 0.01);
    }
}

TEST_CASE("the trace check finds positions that don't match", "[model]")
{
    auto [data, hidden] = test::linearDataset(500);
    data.staticEval[123] += 50.0f;
    const auto check = meltune::checkTraces(data);
    CHECK(check.worstPosition == 123);
    CHECK(check.maxDeviation == Approx(50.0).margin(0.01));
}

TEST_CASE("derivatives match numerical derivatives", "[model][derivatives]")
{
    SECTION("linear terms")
    {
        auto [data, hidden] = test::linearDataset(50);
        CHECK(derivativesMatch(data, hidden, 50));
    }

    SECTION("groups, including clamped inputs")
    {
        auto [data, hidden] = test::groupDataset(200);
        CHECK(derivativesMatch(data, hidden, 200));

        /* negative danger values clamp to low = 0 in some positions */
        auto shifted = hidden;
        const size_t P = data.parameters();
        for (size_t i = 4; i < P; i++) {
            shifted[i] = (i % 2 ? 1.0 : -1.0) * hidden[i];
            shifted[P + i] = (i % 2 ? -1.0 : 1.0) * hidden[P + i];
        }
        CHECK(derivativesMatch(data, shifted, 200));
    }

    SECTION("complexity, including clamped scores")
    {
        auto [data, hidden] = test::complexityDataset(300);
        CHECK(derivativesMatch(data, hidden, 300));

        /* both phases, with an upper limit for mg */
        data.layout.complexity.mg = { .enabled = true, .high = 10.0 };
        CHECK(derivativesMatch(data, hidden, 300));
    }
}

TEST_CASE("the batch gradient is the derivative of the average loss", "[model][gradient]")
{
    auto [data, hidden] = test::groupDataset(400);
    auto params = hidden;
    for (auto& p : params) {
        p *= 0.8; /* away from the optimum */
    }

    const auto targets = meltune::computeTargets(data, 1.0, 1.0);
    for (const auto loss : { meltune::Loss::Mse, meltune::Loss::Bce }) {
        meltune::GradientComputer computer(data.parameters());
        meltune::Parameters gradient(params.size());
        const double total = computer.compute(data, targets, 0, data.size(), params, 1.0, loss, gradient);
        CHECK(total / static_cast<double>(data.size()) == Approx(meltune::averageLoss(data, targets, params, 1.0, loss)));

        for (size_t j = 0; j < params.size(); j++) {
            auto plus = params;
            auto minus = params;
            plus[j] += 1e-3;
            minus[j] -= 1e-3;
            const double numeric = (meltune::averageLoss(data, targets, plus, 1.0, loss) - meltune::averageLoss(data, targets, minus, 1.0, loss)) / 2e-3;
            CHECK(gradient[j] == Approx(numeric).margin(1e-9).epsilon(1e-3));
        }
    }
}

TEST_CASE("targets blend results with search scores", "[model]")
{
    auto [data, hidden] = test::linearDataset(100, 5, true);
    const auto results = meltune::computeTargets(data, 1.0, 1.0);
    const auto scores = meltune::computeTargets(data, 1.0, 0.0);
    const auto half = meltune::computeTargets(data, 1.0, 0.5);

    for (size_t i = 0; i < data.size(); i++) {
        CHECK(results[i] == data.result[i]);
        CHECK(scores[i] == Approx(meltune::sigmoid(1.0, data.score[i])));
        CHECK(half[i] == Approx(0.5 * results[i] + 0.5 * scores[i]));
    }

    /* without scores lambda has no effect */
    auto [plain, hidden2] = test::linearDataset(100);
    const auto unblended = meltune::computeTargets(plain, 1.0, 0.0);
    for (size_t i = 0; i < plain.size(); i++) {
        CHECK(unblended[i] == plain.result[i]);
    }
}

TEST_CASE("the K fit finds the K the results were drawn with", "[model]")
{
    auto [data, hidden] = test::linearDataset(100000);
    CHECK(meltune::fitK(data, meltune::Loss::Bce) == Approx(1.0).margin(0.05));
    CHECK(meltune::fitK(data, meltune::Loss::Mse) == Approx(1.0).margin(0.05));

    /* scaling the evaluation by 2 halves K */
    for (auto& e : data.staticEval) {
        e *= 2.0f;
    }
    CHECK(meltune::fitK(data, meltune::Loss::Bce) == Approx(0.5).margin(0.03));
}

TEST_CASE("position losses add up to the average loss", "[model]")
{
    auto [data, hidden] = test::groupDataset(1000);
    const auto targets = meltune::computeTargets(data, 1.0, 1.0);
    std::vector<double> losses;
    meltune::positionLosses(data, targets, hidden, 1.0, meltune::Loss::Mse, losses);

    REQUIRE(losses.size() == data.size());
    double sum = 0.0;
    for (const double l : losses) {
        sum += l;
    }
    CHECK(sum / static_cast<double>(losses.size()) == Approx(meltune::averageLoss(data, targets, hidden, 1.0, meltune::Loss::Mse)));
}

TEST_CASE("paired loss comparisons", "[model][autostop]")
{
    const std::vector<double> a { 0.5, 0.2, 0.9, 0.4 };

    SECTION("no difference")
    {
        const auto c = meltune::compareLosses(a, a);
        CHECK(c.mean == 0.0);
        CHECK(c.z() == 0.0);
    }

    SECTION("the same improvement everywhere is certain")
    {
        std::vector<double> better = a;
        for (auto& v : better) {
            v -= 0.01;
        }
        const auto c = meltune::compareLosses(better, a);
        CHECK(c.mean == Approx(-0.01));
        CHECK(std::isinf(c.z()));
        CHECK(c.z() < 0.0);
    }

    SECTION("mean and standard error")
    {
        const std::vector<double> b { 0.4, 0.3, 0.7, 0.4 }; /* differences 0.1, -0.1, 0.2, 0.0 */
        const auto c = meltune::compareLosses(a, b);
        CHECK(c.mean == Approx(0.05));
        const double sd = std::sqrt(((0.05 * 0.05) + (0.15 * 0.15) + (0.15 * 0.15) + (0.05 * 0.05)) / 3.0);
        CHECK(c.standardError == Approx(sd / 2.0));
        CHECK(c.z() == Approx(0.05 / (sd / 2.0)));
    }

    SECTION("too few positions")
    {
        CHECK(meltune::compareLosses(std::vector<double> { 1.0 }, std::vector<double> { 0.0 }).z() == 0.0);
    }
}

TEST_CASE("coverage counts linear, group and complexity uses", "[model]")
{
    SECTION("groups")
    {
        auto [data, hidden] = test::groupDataset(500);
        const auto coverage = meltune::computeCoverage(data);
        REQUIRE(coverage.size() == data.parameters());
        CHECK(coverage[0] > 0); /* material: linear */
        CHECK(coverage[4] > 0); /* danger: only in groups */
    }

    SECTION("complexity")
    {
        auto [data, hidden] = test::complexityDataset(500);
        const auto coverage = meltune::computeCoverage(data);
        CHECK(coverage[6] == 500); /* the offset is in every position */
    }
}

TEST_CASE("standard errors shrink with more data", "[model][statistics]")
{
    auto [small, hidden] = test::linearDataset(10000, 9);
    auto [large, hidden2] = test::linearDataset(40000, 9);
    const auto smallErrors = meltune::standardErrors(small, meltune::computeTargets(small, 1.0, 1.0), hidden, 1.0);
    const auto largeErrors = meltune::standardErrors(large, meltune::computeTargets(large, 1.0, 1.0), hidden2, 1.0);

    /* 4x the data: about half the error */
    for (size_t i = 0; i < smallErrors.size(); i++) {
        CHECK(largeErrors[i] / smallErrors[i] == Approx(0.5).margin(0.1));
    }
}

TEST_CASE("unused parameters have an infinite standard error", "[model][statistics]")
{
    constexpr auto infos = MELTUNE_TERM_INFOS(TEST_LINEAR_TERMS);
    meltune::Dataset data(meltune::Layout::fromInfos(infos));
    test::LinearTrace trace {};
    trace.material[0] = 1;
    for (int i = 0; i < 100; i++) {
        data.add({ .result = static_cast<float>(i % 2), .mgFactor = 0.5f, .egFactor = 0.5f, .staticEval = 0.0f }, meltune::flatTrace(trace));
    }
    const auto errors = meltune::standardErrors(data, meltune::computeTargets(data, 1.0, 1.0), data.layout.current, 1.0);
    CHECK(std::isfinite(errors[0]));
    CHECK(std::isinf(errors[1]));
}
