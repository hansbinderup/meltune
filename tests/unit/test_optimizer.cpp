/* optimizers and learning rate schedules */

#include "helpers.h"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

using Catch::Approx;

namespace {

meltune::Parameters stepOnce(meltune::OptimizerConfig config, double gradient, double learningRate, double start = 0.0)
{
    meltune::Optimizer optimizer(config, 1);
    meltune::Parameters params { start };
    optimizer.step(params, meltune::Parameters { gradient }, learningRate);
    return params;
}

}

TEST_CASE("adam's first step", "[optimizer]")
{
    meltune::OptimizerConfig config;

    SECTION("without bias correction it's sqrt(1 - b2) / (1 - b1) = 3.16 times larger")
    {
        CHECK(stepOnce(config, 2.0, 0.5)[0] == Approx(-0.5 * 0.1 * 2.0 / std::sqrt(0.001 * 4.0)));
        CHECK(stepOnce(config, -7.0, 1.0)[0] == Approx(std::sqrt(10.0)).epsilon(1e-6));
    }

    SECTION("with bias correction it's exactly the learning rate")
    {
        config.biasCorrection = true;
        CHECK(stepOnce(config, 2.0, 0.5)[0] == Approx(-0.5));
        CHECK(stepOnce(config, -1e-3, 0.5)[0] == Approx(0.5).epsilon(1e-4));
    }

    SECTION("nadam looks ahead with the momentum")
    {
        config.type = meltune::OptimizerType::NAdam;
        config.biasCorrection = true;
        /* m_hat = g, look ahead: 0.9 * g + 0.1 * g / (1 - 0.9) = 1.9 g */
        CHECK(stepOnce(config, 3.0, 1.0)[0] == Approx(-1.9));
    }

    SECTION("adamw decays the weights")
    {
        config.type = meltune::OptimizerType::AdamW;
        config.weightDecay = 0.1;
        /* no gradient: only the decay */
        CHECK(stepOnce(config, 0.0, 0.5, 10.0)[0] == Approx(10.0 - 0.5 * 0.1 * 10.0));

        config.type = meltune::OptimizerType::Adam;
        CHECK(stepOnce(config, 0.0, 0.5, 10.0)[0] == 10.0);
    }
}

TEST_CASE("every optimizer minimises a quadratic", "[optimizer]")
{
    for (const auto type : { meltune::OptimizerType::Adam, meltune::OptimizerType::AdamW, meltune::OptimizerType::NAdam }) {
        for (const bool biasCorrection : { false, true }) {
            meltune::OptimizerConfig config { .type = type, .biasCorrection = biasCorrection };
            meltune::Optimizer optimizer(config, 2);
            meltune::Parameters params { 0.0, 0.0 };
            const meltune::Parameters target { 3.0, -40.0 };

            for (int step = 0; step < 3000; step++) {
                const double lr = step < 2000 ? 0.5 : 0.05;
                meltune::Parameters gradient { 2.0 * (params[0] - target[0]), 0.02 * (params[1] - target[1]) };
                optimizer.step(params, gradient, lr);
            }

            INFO(meltune::toString(type) << " bias correction " << biasCorrection);
            CHECK(params[0] == Approx(target[0]).margin(0.05));
            CHECK(params[1] == Approx(target[1]).margin(0.05));
            CHECK(optimizer.steps() == 3000);
        }
    }
}

TEST_CASE("learning rate schedules", "[optimizer][schedule]")
{
    meltune::ScheduleConfig s { .learningRate = 2.0, .dropEvery = 25, .dropRate = 0.3, .minFactor = 0.01 };

    SECTION("constant and plateau")
    {
        for (const auto type : { meltune::ScheduleType::Constant, meltune::ScheduleType::Plateau }) {
            s.type = type;
            CHECK(meltune::learningRateAt(s, 0.0, 100) == 2.0);
            CHECK(meltune::learningRateAt(s, 99.0, 100) == 2.0);
        }
    }

    SECTION("step")
    {
        s.type = meltune::ScheduleType::Step;
        CHECK(meltune::learningRateAt(s, 0.0, 100) == Approx(2.0));
        CHECK(meltune::learningRateAt(s, 24.99, 100) == Approx(2.0));
        CHECK(meltune::learningRateAt(s, 25.0, 100) == Approx(0.6));
        CHECK(meltune::learningRateAt(s, 50.0, 100) == Approx(0.18));
    }

    SECTION("cosine")
    {
        s.type = meltune::ScheduleType::Cosine;
        CHECK(meltune::learningRateAt(s, 0.0, 100) == Approx(2.0));
        CHECK(meltune::learningRateAt(s, 50.0, 100) == Approx(2.0 * (0.01 + 0.99 * 0.5)));
        CHECK(meltune::learningRateAt(s, 100.0, 100) == Approx(0.02));
        CHECK(meltune::learningRateAt(s, 150.0, 100) == Approx(0.02)); /* stays at the end */

        double previous = 3.0;
        for (double e = 0.0; e <= 100.0; e += 0.5) {
            const double lr = meltune::learningRateAt(s, e, 100);
            REQUIRE(lr <= previous);
            previous = lr;
        }
    }

    SECTION("warmup ramps up linearly first")
    {
        s.type = meltune::ScheduleType::Cosine;
        s.warmupEpochs = 4;
        CHECK(meltune::learningRateAt(s, 0.0, 100) < 0.01);
        CHECK(meltune::learningRateAt(s, 2.0, 100) == Approx(1.0).epsilon(1e-3));
        CHECK(meltune::learningRateAt(s, 4.0, 100) == Approx(2.0)); /* the cosine starts after the warmup */
    }

    SECTION("names")
    {
        CHECK(meltune::toString(meltune::ScheduleType::Plateau) == "plateau");
        CHECK(meltune::toString(meltune::OptimizerType::NAdam) == "nadam");
        CHECK(meltune::toString(meltune::Loss::Bce) == "bce");
    }
}
