/* the tuning loop: recovering known values, stopping, init, observers */

#include "helpers.h"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

using Catch::Approx;

namespace {

/* records what the tuner reports */
class Recorder : public meltune::Observer {
public:
    void onStart(const meltune::StartReport& r) override
    {
        starts++;
        trainingPositions = r.trainingPositions;
        validationPositions = r.validationPositions;
    }
    void onEpoch(const meltune::EpochReport& e, const meltune::Parameters&) override
    {
        epochs.push_back(e);
    }
    void onCheckpoint(const meltune::Result& r) override
    {
        checkpoints.push_back(r.epoch);
    }
    void onFinish(const meltune::Result&) override
    {
        finishes++;
    }
    void onMessage(const std::string& m) override
    {
        messages.push_back(m);
    }

    bool said(std::string_view text) const
    {
        for (const auto& m : messages) {
            if (m.find(text) != std::string::npos) {
                return true;
            }
        }
        return false;
    }

    int starts = 0;
    int finishes = 0;
    size_t trainingPositions = 0;
    size_t validationPositions = 0;
    std::vector<meltune::EpochReport> epochs;
    std::vector<size_t> checkpoints;
    std::vector<std::string> messages;
};

meltune::Result tune(const meltune::Dataset& data, const meltune::Config& config)
{
    meltune::Observer silent;
    meltune::Tuner tuner(data, config);
    return tuner.run(silent);
}

size_t withinErrorBars(const meltune::Result& result, const std::vector<double>& hidden, double sigmas)
{
    size_t within = 0;
    for (size_t i = 0; i < hidden.size(); i++) {
        const double se = result.statistics.standardError[i];
        within += std::isfinite(se) && std::abs(result.params[i] - hidden[i]) < sigmas * se;
    }
    return within;
}

}

TEST_CASE("tuning recovers the values the data was made with", "[tuner]")
{
    static const auto synthetic = test::linearDataset(200000);
    const auto& [data, hidden] = synthetic;

    struct Variant {
        const char* name;
        meltune::OptimizerType type;
        bool biasCorrection;
        meltune::Loss loss;
        size_t batch;
    };

    for (const auto& v : { Variant { "adam", meltune::OptimizerType::Adam, false, meltune::Loss::Bce, 4096 },
             Variant { "adam, bias corrected", meltune::OptimizerType::Adam, true, meltune::Loss::Bce, 4096 },
             Variant { "nadam", meltune::OptimizerType::NAdam, true, meltune::Loss::Bce, 4096 },
             Variant { "adamw without decay", meltune::OptimizerType::AdamW, true, meltune::Loss::Bce, 4096 },
             Variant { "mse loss", meltune::OptimizerType::Adam, true, meltune::Loss::Mse, 4096 } }) {
        auto config = test::fastConfig();
        config.optimizer.type = v.type;
        config.optimizer.biasCorrection = v.biasCorrection;
        config.loss = v.loss;
        config.batchSize = v.batch;
        if (v.loss == meltune::Loss::Mse) {
            config.schedule.learningRate = 4.0;
            config.epochs = 30;
        }

        const auto result = tune(data, config);
        INFO(v.name);
        CHECK(test::maxError(result.params, hidden) < 15.0);
        CHECK(withinErrorBars(result, hidden, 3.0) >= hidden.size() - 2);
        CHECK(result.roundedValidationLoss == Approx(result.validationLoss).epsilon(1e-3));
        CHECK(result.K == 1.0);
    }
}

TEST_CASE("full batch tuning", "[tuner]")
{
    auto [data, hidden] = test::linearDataset(50000);
    auto config = test::fastConfig(300);
    config.batchSize = 0;
    config.schedule = { .type = meltune::ScheduleType::Constant, .learningRate = 2.0 };
    const auto result = tune(data, config);
    CHECK(test::maxError(result.params, hidden) < 30.0);
}

TEST_CASE("search scores alone (lambda 0) give the values without noise", "[tuner]")
{
    auto [data, hidden] = test::linearDataset(50000, 21, true);
    auto config = test::fastConfig(40);
    config.lambda = 0.0;
    const auto result = tune(data, config);
    CHECK(test::maxError(result.params, hidden) < 2.0);
}

TEST_CASE("groups are tuned through their curve", "[tuner][groups]")
{
    auto [data, hidden] = test::groupDataset(200000);
    const size_t P = data.parameters();

    /* the danger values start 40% too low */
    for (size_t i = 4; i < P; i++) {
        data.layout.current[i] *= 0.6;
        data.layout.current[P + i] *= 0.6;
    }

    auto config = test::fastConfig(30);
    meltune::Tuner tuner(data, config);
    meltune::Observer silent;
    const auto result = tuner.run(silent);

    const auto targets = meltune::computeTargets(data, 1.0, 1.0);
    const double tuned = meltune::averageLoss(data, targets, result.params, 1.0, meltune::Loss::Bce);
    const double truth = meltune::averageLoss(data, targets, hidden, 1.0, meltune::Loss::Bce);
    CHECK(tuned <= truth + 1e-5);
    CHECK(withinErrorBars(result, hidden, 4.0) >= 2 * P - 2);
}

TEST_CASE("complexity is tuned from zero", "[tuner][complexity]")
{
    auto [data, hidden] = test::complexityDataset(200000);
    const size_t P = data.parameters();

    const auto result = tune(data, test::fastConfig(30));

    const auto targets = meltune::computeTargets(data, 1.0, 1.0);
    const double tuned = meltune::averageLoss(data, targets, result.params, 1.0, meltune::Loss::Bce);
    const double truth = meltune::averageLoss(data, targets, hidden, 1.0, meltune::Loss::Bce);
    CHECK(tuned <= truth + 1e-5);
    for (size_t i = P + 4; i < 2 * P; i++) {
        CHECK(std::abs(result.params[i] - hidden[i]) < 4.0 * result.statistics.standardError[i]);
    }
}

TEST_CASE("where tuning starts", "[tuner][init]")
{
    auto config = test::fastConfig(0); /* no epochs: the result is the start */

    SECTION("zero, but group inputs from their current values")
    {
        auto [data, hidden] = test::groupDataset(1000);
        const size_t P = data.parameters();
        const auto result = tune(data, config);
        for (size_t i = 0; i < 4; i++) {
            CHECK(result.params[i] == 0.0);
            CHECK(result.params[P + i] == 0.0);
        }
        for (size_t i = 4; i < P; i++) {
            CHECK(result.params[i] == hidden[i]);
            CHECK(result.params[P + i] == hidden[P + i]);
        }
    }

    SECTION("current")
    {
        auto [data, hidden] = test::linearDataset(1000);
        config.init = meltune::Init::Current;
        CHECK(tune(data, config).params == hidden);
    }
}

TEST_CASE("observers see the whole run", "[tuner]")
{
    auto [data, hidden] = test::linearDataset(10000);
    auto config = test::fastConfig(7);
    config.checkpointInterval = 3;
    config.validationFraction = 0.2;

    Recorder recorder;
    meltune::Tuner tuner(data, config);
    const auto result = tuner.run(recorder);

    CHECK(recorder.starts == 1);
    CHECK(recorder.finishes == 1);
    CHECK(recorder.trainingPositions == 8000);
    CHECK(recorder.validationPositions == 2000);
    CHECK(tuner.trainingData().size() == 8000);
    CHECK(tuner.validationData().size() == 2000);

    REQUIRE(recorder.epochs.size() == 7);
    /* at epochs 3, 6 and the last one - each with the best epoch so far */
    REQUIRE(recorder.checkpoints.size() == 3);
    CHECK(recorder.checkpoints.back() == result.epoch);
    for (size_t e = 0; e < 7; e++) {
        CHECK(recorder.epochs[e].epoch == e + 1);
        CHECK(recorder.epochs[e].bestValidationLoss <= recorder.epochs[e].validationLoss);
    }
    CHECK(result.validationLoss == recorder.epochs[result.epoch - 1].validationLoss);
    CHECK(recorder.epochs.back().eta.count() == 0.0);
}

TEST_CASE("the best validation parameters are returned", "[tuner]")
{
    auto [data, hidden] = test::linearDataset(20000);
    auto config = test::fastConfig(10);
    Recorder recorder;
    meltune::Tuner tuner(data, config);
    const auto result = tuner.run(recorder);

    double best = std::numeric_limits<double>::infinity();
    for (const auto& e : recorder.epochs) {
        best = std::min(best, e.validationLoss);
    }
    CHECK(result.validationLoss == best);
}

TEST_CASE("patience stops a fixed length run early", "[tuner]")
{
    auto [data, hidden] = test::linearDataset(20000);
    auto config = test::fastConfig(500);
    config.schedule = { .type = meltune::ScheduleType::Constant, .learningRate = 2.0 };
    config.patience = 3;

    Recorder recorder;
    meltune::Tuner tuner(data, config);
    tuner.run(recorder);
    CHECK(recorder.epochs.size() < 500);
    CHECK(recorder.said("stopping early"));
}

TEST_CASE("without a validation set the training loss picks the best epoch", "[tuner]")
{
    auto [data, hidden] = test::linearDataset(100000);
    auto config = test::fastConfig(20);
    config.validationFraction = 0.0;
    Recorder recorder;
    meltune::Tuner tuner(data, config);
    const auto result = tuner.run(recorder);

    CHECK(recorder.validationPositions == 0);
    REQUIRE(result.epoch > 0);
    CHECK(recorder.epochs[result.epoch - 1].validationLoss == recorder.epochs[result.epoch - 1].trainLoss);
    CHECK(test::maxError(result.params, hidden) < 20.0);
}

TEST_CASE("auto stop decides the number of epochs", "[tuner][autostop]")
{
    SECTION("it converges by itself and recovers the values")
    {
        auto [data, hidden] = test::linearDataset(200000);
        auto config = test::fastConfig();
        config.autoStop.enabled = true;

        Recorder recorder;
        meltune::Tuner tuner(data, config);
        const auto result = tuner.run(recorder);

        CHECK(recorder.epochs.size() < config.autoStop.maxEpochs);
        CHECK(recorder.said("converged"));
        CHECK(test::maxError(result.params, hidden) < 15.0);

        /* the learning rate only goes down, by the drop rate, at most maxDrops times */
        size_t drops = 0;
        for (size_t e = 1; e < recorder.epochs.size(); e++) {
            const double ratio = recorder.epochs[e].learningRate / recorder.epochs[e - 1].learningRate;
            if (ratio < 1.0) {
                CHECK(ratio == Approx(config.schedule.dropRate));
                drops++;
            } else {
                CHECK(ratio == 1.0);
            }
        }
        CHECK(drops == config.autoStop.maxDrops);
        CHECK(recorder.epochs.back().learningRateDrops == config.autoStop.maxDrops);
    }

    SECTION("it stops when the tune overfits")
    {
        /* results are coin flips, so everything the tune learns is noise: the training loss keeps
         * falling while the validation loss gets worse */
        const std::array<meltune::TermInfo, 1> infos { meltune::TermInfo { "noise", 300 } };
        meltune::Dataset data(meltune::Layout::fromInfos(infos));
        std::mt19937_64 rng { 5 };
        std::uniform_int_distribution<int> index(0, 299);
        std::uniform_int_distribution<int> coin(0, 1);
        for (int n = 0; n < 2000; n++) {
            std::vector<int16_t> trace(300, 0);
            for (int k = 0; k < 10; k++) {
                trace[static_cast<size_t>(index(rng))] = static_cast<int16_t>(coin(rng) ? 1 : -1);
            }
            data.add({ .result = static_cast<float>(coin(rng)), .mgFactor = 0.5f, .egFactor = 0.5f, .staticEval = 0.0f }, trace);
        }

        auto config = test::fastConfig();
        config.autoStop.enabled = true;
        config.batchSize = 64;
        config.validationFraction = 0.5;

        Recorder recorder;
        meltune::Tuner tuner(data, config);
        const auto result = tuner.run(recorder);

        CHECK(recorder.said("overfitting"));
        CHECK(result.epoch < recorder.epochs.size());
        CHECK(recorder.epochs.back().trainLoss < result.trainLoss);
    }

    SECTION("the hard limit")
    {
        auto [data, hidden] = test::linearDataset(5000);
        auto config = test::fastConfig();
        config.autoStop.enabled = true;
        config.autoStop.maxEpochs = 4;

        Recorder recorder;
        meltune::Tuner tuner(data, config);
        tuner.run(recorder);
        CHECK(recorder.epochs.size() == 4);
    }

    SECTION("it needs a validation set")
    {
        auto [data, hidden] = test::linearDataset(1000);
        auto config = test::fastConfig();
        config.autoStop.enabled = true;
        config.validationFraction = 0.0;
        CHECK_THROWS_AS(tune(data, config), std::invalid_argument);
    }
}

TEST_CASE("freeze patterns select parameters", "[tuner][freeze]")
{
    constexpr auto infos = MELTUNE_TERM_INFOS(TEST_LINEAR_TERMS); /* material[4] at 0, bonus[8] at 4, P = 12 */
    const auto layout = meltune::Layout::fromInfos(infos);

    CHECK(meltune::frozenIndices(layout, { "material" }) == std::vector<size_t> { 0, 1, 2, 3, 12, 13, 14, 15 });
    CHECK(meltune::frozenIndices(layout, { "material.mg" }) == std::vector<size_t> { 0, 1, 2, 3 });
    CHECK(meltune::frozenIndices(layout, { "bonus[2]" }) == std::vector<size_t> { 6, 18 });
    CHECK(meltune::frozenIndices(layout, { "bonus[7].eg" }) == std::vector<size_t> { 23 });
    CHECK(meltune::frozenIndices(layout, { "bonus[7].eg", "bonus[7]" }) == std::vector<size_t> { 11, 23 });

    CHECK_THROWS_AS(meltune::frozenIndices(layout, { "mobility" }), std::invalid_argument);
    CHECK_THROWS_AS(meltune::frozenIndices(layout, { "bonus[8]" }), std::invalid_argument);
    CHECK_THROWS_AS(meltune::frozenIndices(layout, { "bonus[x]" }), std::invalid_argument);
}

TEST_CASE("frozen values keep the engine's current values", "[tuner][freeze]")
{
    auto [data, hidden] = test::linearDataset(20000);
    const size_t P = data.parameters();
    data.layout.current[5] = 33.0; /* bonus[1] mg, away from the hidden value */

    auto config = test::fastConfig(5);
    config.freeze = { "bonus[1].mg", "material.eg" };
    config.optimizer.type = meltune::OptimizerType::AdamW;
    config.optimizer.weightDecay = 0.01;

    const auto result = tune(data, config);
    CHECK(result.params[5] == 33.0);
    for (size_t i = 0; i < 4; i++) {
        CHECK(result.params[P + i] == hidden[P + i]);
    }
    CHECK(result.params[6] != 0.0); /* the rest is tuned */
}
