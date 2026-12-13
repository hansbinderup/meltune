/* command line options of the tuner */

#include "meltune/options.h"

#include <catch2/catch_test_macros.hpp>

#include <regex>
#include <string>
#include <vector>

namespace {

meltune::Options parse(std::vector<std::string> args, std::vector<std::string>* rest = nullptr)
{
    meltune::Options options;
    auto remaining = meltune::parseOptions(args, options);
    if (rest) {
        *rest = remaining;
    }
    return options;
}

}

TEST_CASE("defaults", "[options]")
{
    const auto o = parse({});
    CHECK(o.config.epochs == 100);
    CHECK(o.config.batchSize == 16384);
    CHECK_FALSE(o.config.autoStop.enabled);
    CHECK_FALSE(o.config.optimizer.biasCorrection);
    CHECK(o.config.schedule.type == meltune::ScheduleType::Step);
    CHECK(o.config.loss == meltune::Loss::Mse);
    CHECK(o.config.init == meltune::Init::Zero);
    CHECK_FALSE(o.config.K.has_value());
    CHECK_FALSE(o.plain);
}

TEST_CASE("every option sets its value", "[options]")
{
    const auto o = parse({ "--epochs", "7", "--batch", "0", "--lr", "0.5", "--weight-decay", "0.01", "--drop-every", "10",
        "--drop-rate", "0.5", "--warmup", "2", "--min-lr", "0.1", "--k", "3", "--lambda", "0.7", "--validation", "0.2",
        "--patience", "4", "--checkpoint", "5", "--threads", "2", "--seed", "99", "--positions", "1000", "--json", "out.json",
        "--log", "log.jsonl", "--optimizer", "nadam", "--schedule", "cosine", "--loss", "bce", "--init", "current", "--plain",
        "--bias-correction", "--auto-z", "1.5", "--auto-patience", "6", "--auto-drops", "2", "--max-epochs", "50" });

    const auto& c = o.config;
    CHECK(c.epochs == 7);
    CHECK(c.batchSize == 0);
    CHECK(c.schedule.learningRate == 0.5);
    CHECK(c.optimizer.weightDecay == 0.01);
    CHECK(c.schedule.dropEvery == 10);
    CHECK(c.schedule.dropRate == 0.5);
    CHECK(c.schedule.warmupEpochs == 2);
    CHECK(c.schedule.minFactor == 0.1);
    CHECK(c.K == 3.0);
    CHECK(c.lambda == 0.7);
    CHECK(c.validationFraction == 0.2);
    CHECK(c.patience == 4);
    CHECK(c.checkpointInterval == 5);
    CHECK(c.threads == 2);
    CHECK(c.seed == 99);
    CHECK(o.maxPositions == 1000);
    CHECK(o.jsonOutput == "out.json");
    CHECK(o.logOutput == "log.jsonl");
    CHECK(c.optimizer.type == meltune::OptimizerType::NAdam);
    CHECK(c.schedule.type == meltune::ScheduleType::Cosine);
    CHECK(c.loss == meltune::Loss::Bce);
    CHECK(c.init == meltune::Init::Current);
    CHECK(o.plain);
    CHECK(c.optimizer.biasCorrection);
    CHECK(c.autoStop.threshold == 1.5);
    CHECK(c.autoStop.patience == 6);
    CHECK(c.autoStop.maxDrops == 2);
    CHECK(c.autoStop.maxEpochs == 50);
}

TEST_CASE("--freeze can be repeated", "[options]")
{
    const auto o = parse({ "--freeze", "pawnSquareRuleBonus.mg", "--freeze", "psqtKings" });
    CHECK(o.config.freeze == std::vector<std::string> { "pawnSquareRuleBonus.mg", "psqtKings" });
}

TEST_CASE("--epochs auto", "[options]")
{
    const auto o = parse({ "--epochs", "auto" });
    CHECK(o.config.autoStop.enabled);
}

TEST_CASE("positional arguments and unknown options are left to the caller", "[options]")
{
    std::vector<std::string> rest;
    parse({ "data.mlt", "--engine-flag", "x", "--epochs", "3", "more" }, &rest);
    CHECK(rest == std::vector<std::string> { "data.mlt", "--engine-flag", "x", "more" });
}

TEST_CASE("bad values are errors", "[options]")
{
    CHECK_THROWS_AS(parse({ "--epochs" }), std::invalid_argument);
    CHECK_THROWS_AS(parse({ "--epochs", "many" }), std::invalid_argument);
    CHECK_THROWS_AS(parse({ "--lr", "fast" }), std::invalid_argument);
    CHECK_THROWS_AS(parse({ "--optimizer", "sgd" }), std::invalid_argument);
    CHECK_THROWS_AS(parse({ "--schedule", "exp" }), std::invalid_argument);
    CHECK_THROWS_AS(parse({ "--loss", "mae" }), std::invalid_argument);
    CHECK_THROWS_AS(parse({ "--init", "random" }), std::invalid_argument);
}

TEST_CASE("every option in the help text is understood", "[options]")
{
    const std::string help(meltune::s_optionsHelp);
    const std::regex flag(R"(^  (--[a-z-]+))", std::regex::multiline);

    size_t flags = 0;
    for (auto it = std::sregex_iterator(help.begin(), help.end(), flag); it != std::sregex_iterator(); ++it) {
        const std::string name = (*it)[1];
        std::vector<std::string> args { name };
        if (name != "--plain" && name != "--bias-correction") {
            /* a value that every option accepts */
            const bool word = name == "--optimizer" || name == "--schedule" || name == "--loss" || name == "--init";
            args.push_back(word ? (name == "--optimizer" ? "adam" : name == "--schedule" ? "step"
                                          : name == "--loss"                             ? "mse"
                                                                                         : "zero")
                                : "1");
        }

        std::vector<std::string> rest;
        INFO(name);
        CHECK_NOTHROW(parse(args, &rest));
        CHECK(rest.empty());
        flags++;
    }
    CHECK(flags > 25);
}
